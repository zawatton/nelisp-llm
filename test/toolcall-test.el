;;; toolcall-test.el --- Tool-call PEG and stream tests -*- lexical-binding: t; -*-

(load (expand-file-name "../lisp/nl-llm-stack-paths.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)
(require 'nl-llm-toolcall)

(defvar nl-llm-toolcall-test-failures 0)
(defvar nl-llm-toolcall-test-count 0)

(defun nl-llm-toolcall-test-check (name condition)
  "Record check NAME, failing when CONDITION is nil."
  (setq nl-llm-toolcall-test-count (1+ nl-llm-toolcall-test-count))
  (setq condition (not (null condition)))
  (unless condition (setq nl-llm-toolcall-test-failures
                          (1+ nl-llm-toolcall-test-failures)))
  (princ (format "%-48s %s\n" name (if condition "PASS" "FAIL"))))

(defun nl-llm-toolcall-test-grammar-line-p (prefix substring grammar)
  "Return non-nil when a GRAMMAR line begins with PREFIX and contains SUBSTRING."
  (cl-some (lambda (line)
             (and (string-prefix-p prefix line) (string-search substring line)))
           (split-string grammar "\n" t)))

(defun nl-llm-toolcall-test-reference-fixture-p (fixture contents)
  "Check the summary in reference FIXTURE text CONTENTS."
  (let ((found
         (cond
          ((equal fixture "llama-b13726-chat-template.txt")
           (string-search "All tests passed successfully" contents))
          ((equal fixture "llama-b13726-chat.txt")
           (string-search "[chat] All tests passed!" contents))
          (t (and (string-search "failures   : 0" contents)
                  (string-search
                   (if (equal fixture "llama-b13726-chat-auto-parser.txt")
                       "assertions : 531" "assertions : 215")
                   contents))))))
    (not (null found))))

(defun nl-llm-toolcall-test-node-count (nodes)
  "Count NODES and their recursive children."
  (cl-loop for node in nodes sum
           (1+ (nl-llm-toolcall-test-node-count (plist-get node :children)))))

(defun nl-llm-toolcall-test-unhex (hex)
  "Decode byte hex string HEX into an unibyte string."
  (let ((index 0) (bytes ""))
    (while (< index (length hex))
      (setq bytes (concat bytes
                          (unibyte-string
                           (string-to-number (substring hex index (+ index 2)) 16)))
            index (+ index 2)))
    bytes))

(defun nl-llm-toolcall-test-minimax-expand (text)
  "Expand compact MiniMax fixture TEXT namespace and newline markers."
  (let ((cursor 0) (start 0) (length (length text)) pieces)
    (while (< cursor length)
      (let ((char (aref text cursor)))
        (when (memq char '(1 2))
          (when (> cursor start) (push (substring text start cursor) pieces))
          (push (if (= char 1) "]<]minimax[>[" "\n") pieces)
          (setq start (1+ cursor)))
        (setq cursor (1+ cursor))))
    (when (< start length) (push (substring text start length) pieces))
    (apply #'concat (nreverse pieces))))

(defun nl-llm-toolcall-test-node-signature (nodes)
  "Return a pre-order signature for NODES, including text and spans."
  (let (items)
    (cl-labels ((visit (node)
                  (let ((bytes (encode-coding-string (or (plist-get node :text) "")
                                                     'utf-8 t)))
                    (push (format "%s|%d|%d|%d|%s"
                                  (or (plist-get node :tag) (plist-get node :rule) "")
                                  (plist-get node :start) (plist-get node :end)
                                  (if (plist-get node :partial) 1 0)
                                  (mapconcat (lambda (byte) (format "%02x" byte))
                                             (string-to-list bytes) ""))
                          items)
                    (mapc #'visit (plist-get node :children)))))
      (mapc #'visit nodes))
    (mapconcat #'identity (nreverse items) ";")))

(defun nl-llm-toolcall-test-random-parser (shape first second)
  "Build reference parser SHAPE with FIRST and SECOND literal parameters."
  (pcase (string-to-number shape)
    (0 (nl-llm-peg-literal first))
    (1 (nl-llm-peg-sequence (nl-llm-peg-literal first)
                            (nl-llm-peg-literal second)))
    (2 (nl-llm-peg-choice (nl-llm-peg-literal first)
                          (nl-llm-peg-literal second)))
    (3 (nl-llm-peg-optional (nl-llm-peg-literal first)))
    (4 (nl-llm-peg-repeat (nl-llm-peg-literal first) 0 2))
    (5 (nl-llm-peg-chars "abxyz" 1 2))
    (6 (nl-llm-peg-any))
    (7 (nl-llm-peg-token-set (list first second)))
    (8 (nl-llm-peg-peek (nl-llm-peg-literal first)))
    (9 (nl-llm-peg-negate (nl-llm-peg-literal first)))
    (10 (nl-llm-peg-until first))
    (11 (nl-llm-peg-through (nl-llm-peg-literal second)
                            (nl-llm-peg-literal first)))
    (12 (nl-llm-peg-sequence (nl-llm-peg-start) (nl-llm-peg-literal first)))
    (13 (nl-llm-peg-sequence (nl-llm-peg-literal first) (nl-llm-peg-end)))
    (14 (nl-llm-peg-space))
    (15 (nl-llm-peg-chars "^ab" 1 1))
    (16 (nl-llm-peg-tag "sample" (nl-llm-peg-literal first)))
    (17 (nl-llm-peg-atomic (nl-llm-peg-literal first)))
    (18 (nl-llm-peg-quoted-string))
    (19 (nl-llm-peg-json))
    (20 (nl-llm-peg-sequence
         (nl-llm-peg-choice (nl-llm-peg-literal first)
                            (nl-llm-peg-literal second))
         (nl-llm-peg-optional (nl-llm-peg-literal "x"))))
    (21 (nl-llm-peg-sequence
         (nl-llm-peg-repeat
          (nl-llm-peg-choice (nl-llm-peg-literal first)
                             (nl-llm-peg-literal second)) 1 2)
         (nl-llm-peg-literal "#")))
    (22 (nl-llm-peg-sequence
         (nl-llm-peg-tag "outer"
                         (nl-llm-peg-sequence
                          (nl-llm-peg-literal first)
                          (nl-llm-peg-tag "inner" (nl-llm-peg-literal second))))
         (nl-llm-peg-end)))
    (23 (nl-llm-peg-through-branches
         (nl-llm-peg-literal first)
         (list (list (nl-llm-peg-literal "!") (nl-llm-peg-literal second))
               (list (nl-llm-peg-literal "?") (nl-llm-peg-literal first)))
         t))
    (24 (let ((rule (nl-llm-peg-rule-ref "sample-rule")))
          (nl-llm-peg-define-rule rule (nl-llm-peg-literal first))))
    (25 (let ((rule (nl-llm-peg-rule-ref "recursive-rule")))
          (nl-llm-peg-define-rule
           rule (nl-llm-peg-choice
                 (nl-llm-peg-sequence (nl-llm-peg-literal first) rule)
                 (nl-llm-peg-literal first)))
          rule))
    (26 (nl-llm-peg-trigger-rule-start
         "trigger-call" (nl-llm-peg-choice (nl-llm-peg-literal "!")
                                            (nl-llm-peg-literal "?"))
         (nl-llm-peg-literal first)))))

(defun nl-llm-toolcall-test-schema-reference-pass-p ()
  "Compare schema-shaped call arguments with the b13726 wrapper fixture."
  (let* ((schema '(:type "object" :required ("count" "mode")
                   :properties (:count (:type "integer" :minimum 1 :maximum 4)
                               :mode (:enum ("fast" "safe")))))
         (wrapped (nl-llm-peg-schema (nl-llm-peg-json) "schema-wrapper" schema))
         (tools (list (list :name "lookup" :parameters schema)))
         (parser (nl-llm-toolcall-parser "function call"
                                         (list :format 'json :tools tools)))
         (count 0)
         (mismatches 0))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/llama-b13726-schema-wrapper.tsv")
      (goto-char (point-min))
      (while (not (eobp))
        (let* ((fields (split-string (buffer-substring-no-properties
                                      (line-beginning-position) (line-end-position)) "\t"))
               (text (concat "{\"name\":\"lookup\",\"arguments\":" (car fields) "}"))
               (result (nl-llm-toolcall-parse parser text nil)))
          (setq count (1+ count))
          (unless (and (equal (cadr fields) "success")
                       (eq 'success (plist-get (nl-llm-peg-parse wrapped (car fields))
                                               :status))
                       (= 1 (length (plist-get result :tool-calls))))
            (setq mismatches (1+ mismatches))))
        (forward-line 1)))
    (and (= count 6) (= mismatches 0))))

(defun nl-llm-toolcall-test-schema-grammar-reference-pass-p ()
  "Compare selected schema GBNF productions with generated b13726 output."
  (let ((cases '(("const-string" . (:const "ready"))
                 ("const-number" . (:const 7))
                 ("enum-string" . (:enum ("ready" "wait")))
                 ("type-string" . (:type "string"))
                 ("type-number" . (:type "number"))
                 ("type-integer" . (:type "integer"))
                 ("type-boolean" . (:type "boolean"))
                 ("type-null" . (:type "null"))
                 ("type-object" . (:type "object"))
                 ("type-array" . (:type "array"))
                 ("any-value" . nil)
                 ("schema-true" . t)
                 ("schema-false" . :false)
                 ("schema-type-empty-array" . (:type []))
                 ("schema-type-invalid-union-item" . (:type ("string" 5)))
                 ("schema-type-invalid-scalar" . (:type 5))
                 ("schema-enum-empty" . (:enum []))
                 ("schema-anyof-empty" . (:anyOf []))
                 ("schema-oneof-empty-precedence" . (:oneOf []
                                                      :anyOf ((:const "ready"))))
                 ("schema-properties-invalid" . (:type "object" :properties 5))
                 ("schema-additional-invalid" . (:type "object" :additionalProperties 5))
                 ("schema-minitems-negative" . (:type "array" :items (:type "integer")
                                                   :minItems -1))
                 ("schema-maxitems-fractional" . (:type "array" :items (:type "integer")
                                                  :maxItems 2.0))
                 ("schema-minitems-string" . (:type "array" :items (:type "integer")
                                              :minItems "1"))
                 ("schema-pattern-invalid" . (:type "string" :pattern 5))
                 ("schema-format-invalid" . (:type "string" :format :false))
                 ("schema-minlength-negative" . (:type "string" :minLength -1))
                 ("schema-maxlength-fractional" . (:type "string" :maxLength 2.0))
                 ("schema-minlength-string" . (:type "string" :minLength "1"))
                 ("schema-object-invalid-format-ignored" . (:properties (:a (:type "string"))
                                                                        :format 5))
                 ("schema-array-invalid-format-ignored" . (:items (:type "string")
                                                             :format 5))
                 ("schema-required-invalid-type-ignored" . (:type "object"
                                                               :required "name"
                                                               :properties (:name (:type "string"))))
                 ("schema-required-nonstring-entry-ignored" . (:type "object"
                                                                :required (7)
                                                                :properties (:name (:type "string"))))
                 ("schema-required-unknown-name-ignored" . (:type "object"
                                                             :required ("ghost")
                                                             :properties (:name (:type "string"))))
                 ("ref-invalid-type" . (:$ref 5))
                 ("ref-unsupported-uri" . (:$ref "https://example.com/schema"))
                 ("ref-object-missing" . (:$ref "#/$defs/missing"))
                 ("ref-traverse-scalar" . (:$defs (:a 1) :$ref "#/$defs/a/foo"))
                 ("ref-array-index-out-of-range" . (:$defs
                                                     (:a [(:type "string")])
                                                     :$ref "#/$defs/a/2"))
                 ("schema-property-missing-ref" . (:type "object"
                                                    :properties
                                                    (:bad (:$ref "#/$defs/missing"))))
                 ("schema-property-invalid-pattern" . (:type "object"
                                                        :properties
                                                        (:text (:type "string" :pattern 5))))
                 ("schema-property-invalid-array-count" . (:type "object"
                                                            :properties
                                                            (:items (:type "array" :minItems -1))))
                 ("schema-allof-invalid-descendant" . (:allOf
                                                        ((:type "object"
                                                          :properties (:bad :false)))))
                 ("schema-allof-object-and-false" . (:allOf
                                                      ((:type "object"
                                                        :properties (:known (:type "string")))
                                                       :false)))
                 ("schema-anyof-invalid-descendant" . (:anyOf
                                                        ((:type "object"
                                                          :properties (:bad :false)))))
                 ("schema-minimum-invalid-type" . (:type "integer" :minimum "1"))
                 ("schema-exclusive-minimum-invalid-but-shadowed" .
                  (:type "integer" :minimum 1 :exclusiveMinimum "2"))
                 ("schema-maximum-invalid-type" . (:type "integer" :maximum nil))
                 ("schema-exclusive-maximum-invalid-but-shadowed" .
                  (:type "integer" :maximum 4 :exclusiveMaximum :false))
                 ("schema-unknown-type" . (:type "mystery"))
                 ("schema-unknown-type-const-precedence" .
                  (:type "mystery" :const "fixed"))
                 ("schema-unknown-type-enum-precedence" .
                  (:type "mystery" :enum ("fixed" "other")))
                 ("schema-minitems-overflow-int" . (:type "array" :minItems 2147483648))
                 ("schema-minlength-overflow-int" .
                  (:type "string" :minLength 2147483648))
                 ("schema-type-array-invalid-integer-bound" .
                  (:type ("string" "integer") :minimum "bad"))
                 ("allof-nonnumeric" . (:allOf ((:type "string") (:type "integer"))))
                 ("allof-number-only" . (:allOf ((:type "number" :minimum 1)
                                                 (:type "number" :maximum 5))))
                 ("allof-disjoint-integers" . (:allOf
                                                ((:type "integer" :minimum 5)
                                                 (:type "integer" :maximum 2))))
                 ("allof-disjoint-enums" . (:allOf ((:enum ("x")) (:enum ("y")))))
                 ("allof-empty-schemas" . (:allOf (nil nil)))
                 ("type-union" . (:type ("string" "null")))
                 ("type-union-integer" . (:type ("integer" "string")))
                 ("type-union-length" . (:type ("integer" "string") :minLength 2 :maxLength 4))
                 ("type-union-object-array" . (:type ("object" "array")
                                                :properties (:name (:type "string"))
                                                :items (:type "integer")))
                 ("type-union-anyof-precedence" . (:type ("string" "null")
                                                     :anyOf ((:const "only"))))
                 ("type-invalid-const-precedence" . (:type 5 :const "ready"))
                 ("anyof-invalid-type-precedence" . (:type (5)
                                                   :anyOf ((:const "ready"))))
                 ("ref-local-definition" . (:$defs (:label (:const "ready"))
                                             :$ref "#/$defs/label"))
                 ("ref-empty-path-segment" . (:type "object"
                                              :properties (:target (:$ref "#/$defs//label"))
                                              :$defs (: (:label (:const "ready")))))
                 ("ref-array-index-prefix" . (:type "object"
                                               :properties (:target (:$ref "#/$defs/1tail"))
                                               :$defs ((:const 0) (:const 1))))
                 ("ref-array-index-whitespace-sign" . (:type "object"
                                                       :properties (:target
                                                        (:$ref "#/$defs/ +1tail"))
                                                       :$defs ((:const 0) (:const 1))))
                 ("ref-array-index-unsigned-wrap" . (:type "object"
                                                      :properties (:target
                                                       (:$ref "#/$defs/-18446744073709551615"))
                                                      :$defs ((:const 0) (:const 1))))
                 ("anyof-const" . (:anyOf ((:const "ready") (:const "wait"))))
                 ("oneof-const" . (:oneOf ((:const "ready") (:const "wait"))))
                 ("string-bounds" . (:type "string" :minLength 1 :maxLength 3))
                 ("object-required" . (:type "object" :required ("name")
                                        :properties (:name (:const "Ada"))))
                 ("object-optional" . (:type "object" :required ("name")
                                        :properties (:name (:const "Ada")
                                                     :flag (:const t))))
                 ("array-items" . (:type "array" :items (:const "x")
                                   :minItems 1 :maxItems 2))
                 ("array-optional" . (:type "array" :items (:const "x")
                                      :maxItems 2))
                 ("array-unbounded" . (:type "array" :items (:const "x")))
                 ("array-empty" . (:type "array" :items (:const "x") :maxItems 0))
                 ("array-nested-bounded" . (:type "array" :items
                                              (:type "array" :items
                                               (:type "integer" :minimum 1 :maximum 3)
                                               :minItems 1 :maxItems 2)
                                              :minItems 2 :maxItems 3))
                 ("array-inferred" . (:items (:const "x") :minItems 1 :maxItems 2))
                 ("string-inferred" . (:minLength 1 :maxLength 3))
                 ("tuple-two" . (:type "array" :items ((:const "x") (:const 2))))
                 ("tuple-empty" . (:type "array" :items []))
                 ("prefix-items" . (:type "array" :prefixItems
                                      [(:const "x") (:const 2)]))
                 ("allof-single" . (:allOf ((:const "x"))))
                 ("allof-objects" . (:allOf
                                     ((:type "object" :properties
                                       (:left (:type "string")) :required ("left"))
                                      (:type "object" :properties
                                       (:right (:const 2))))))
                 ("allof-enums" . (:allOf
                                   ((:enum ("z" "same" "a"))
                                    (:enum ("same" "b")))))
                 ("allof-single-object" . (:allOf
                                           ((:type "object" :properties
                                             (:optional (:type "string"))))))
                 ("allof-object-and-leaf" . (:allOf
                                              ((:type "object" :properties
                                                (:required (:type "string")))
                                               (:const 7))))
                 ("allof-single-enum" . (:allOf ((:enum ("z" "a")))))
                 ("allof-array-fallback" . (:allOf
                                             ((:type "array" :items (:type "integer"))
                                              (:type "array" :items (:type "string")))))
                 ("integer-range" . (:type "integer" :minimum 12 :maximum 34))
                 ("integer-negative" . (:type "integer" :minimum -14 :maximum -3))
                 ("integer-cross-zero" . (:type "integer" :minimum -5 :maximum 7))
                 ("integer-minimum" . (:type "integer" :minimum 1234))
                 ("integer-maximum" . (:type "integer" :maximum -123))
                 ("integer-fractional" . (:type "integer" :minimum 2.3 :maximum 6.1))
                 ("integer-exclusive" . (:type "integer" :exclusiveMinimum 10.4 :exclusiveMaximum 20.6))
                 ("allof-integer-range" . (:allOf
                                           ((:type "integer" :minimum 10 :maximum 25)
                                            (:type "integer" :minimum 17 :maximum 20))))
                 ("format-uuid" . (:type "string" :format "uuid"))
                 ("format-date" . (:type "string" :format "date"))
                 ("format-time" . (:type "string" :format "time"))
                 ("format-date-time" . (:type "string" :format "date-time"))
                 ("format-unknown-email" . (:type "string" :format "email"))
                 ("format-unknown-uri" . (:type "string" :format "uri"))
                 ("format-unknown-ipv4" . (:type "string" :format "ipv4"))
                 ("format-unknown-date-time" . (:type "string" :format "dateTime"))
                 ("pattern-literal" . (:type "string" :pattern "^hello$"))
                 ("pattern-digits" . (:type "string" :pattern "^[0-9]+$"))
                 ("pattern-dot-group" . (:type "string" :pattern "^(?:ab|cd).*$"))
                 ("pattern-bounded" . (:type "string" :pattern "^x{2,4}$"))
                 ("pattern-escaped" . (:type "string" :pattern "^a\\.b$"))
                 ("pattern-unanchored" . (:type "string" :pattern "hello"))
                 ("pattern-lookahead" . (:type "string" :pattern "^(?=a)a$"))
                 ("pattern-negative-lookahead" . (:type "string" :pattern "^(?!a)b$"))
                 ("pattern-positive-lookbehind" . (:type "string" :pattern "(?<=ab)c"))
                 ("pattern-negative-lookbehind" . (:type "string" :pattern "(?<!ab)c"))
                 ("pattern-word-boundary" . (:type "string" :pattern "^\\bword\\b$"))
                 ("pattern-inline-case" . (:type "string" :pattern "(?i)^abc$"))
                 ("pattern-inline-multiline" . (:type "string" :pattern "(?m)^a$"))
                 ("pattern-named-capture" . (:type "string" :pattern "^(?<word>ab)$"))
                 ("pattern-backreference" . (:type "string" :pattern "^(ab)\\1$"))
                 ("pattern-lazy-repeat" . (:type "string" :pattern "^a+?$"))
                 ("pattern-possessive-repeat" . (:type "string" :pattern "^a++$"))
                 ("pattern-over-format" . (:type "string" :pattern "^x+$" :format "uuid"))
                 ("pattern-over-length" . (:type "string" :pattern "^x+$" :minLength 2 :maxLength 4))
                 ("format-over-length" . (:type "string" :format "uuid" :minLength 2 :maxLength 4))
                 ("object-additional-any" . (:type "object" :required ("name")
                                             :properties (:name (:type "string"))
                                             :additionalProperties t))
                 ("object-additional-schema" . (:type "object"
                                                :properties (:name (:type "string")
                                                            :flag (:type "boolean"))
                                                :additionalProperties (:type "integer")))
                 ("object-additional-empty" . (:type "object" :additionalProperties t))
                 ("object-additional-false" . (:type "object"
                                                :properties (:name (:type "string"))
                                                :additionalProperties :false))
                 ("ref-primitive" . (:$defs (:Slug (:type "string" :minLength 1 :maxLength 4))
                                      :$ref "#/$defs/Slug"))
                 ("ref-recursive-object" . (:$defs
                                            (:Node (:type "object" :required ("value")
                                                   :properties
                                                   (:value (:type "integer")
                                                    :next (:anyOf
                                                           ((:$ref "#/$defs/Node")
                                                            (:type "null"))))))
                                            :$ref "#/$defs/Node"))
                 ("ref-array-index" . (:$defs ((:type "integer" :minimum 2 :maximum 5))
                                        :type "object"
                                        :properties (:count (:$ref "#/$defs/0"))))))
        (count 0)
        (mismatches 0))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/llama-b13726-schema-grammar.tsv")
      (goto-char (point-min))
      (while (not (eobp))
        (let* ((line (buffer-substring-no-properties
                      (line-beginning-position) (line-end-position)))
               (fields (split-string line "\t"))
               (schema (cdr (assoc (car fields) cases)))
               (reference (nl-llm-toolcall-test-unhex (cadr fields)))
               (reference-error (string-prefix-p "ERROR:" reference))
               (actual
                (condition-case error-data
                    (nl-llm-peg-grammar
                     (nl-llm-peg-schema (nl-llm-peg-json) "schema-wrapper" schema))
                  (error (concat "ERROR:" (error-message-string error-data)))))
               (rule-regexp "^\\(?:root\\|schema-wrapper\\) ::= .*$")
               (reference-line
                (sort (cl-remove-if-not (lambda (line) (string-match-p rule-regexp line))
                                        (split-string reference "\n" t))
                      #'string<))
               (actual-line
                (sort (cl-remove-if-not (lambda (line) (string-match-p rule-regexp line))
                                        (split-string actual "\n" t))
                      #'string<))
               (schema-rule-regexp
                "^\\(?:schema-wrapper\\(?:-[^ ]+\\)?\\|ref[^ ]+\\) ::= ")
               (reference-rules
                (sort (cl-remove-if-not (lambda (rule)
                                          (string-match-p schema-rule-regexp rule))
                                        (split-string reference "\n" t))
                      #'string<))
               (actual-rules
                (sort (cl-remove-if-not (lambda (rule)
                                          (string-match-p schema-rule-regexp rule))
                                        (split-string actual "\n" t))
                      #'string<))
               (reference-integer-rules
                (cl-remove-if-not (lambda (rule)
                                    (string-match-p "^\\(?:integer\\|integral-part\\) ::= "
                                                    rule))
                                  (split-string reference "\n" t)))
               (actual-integer-rules
                (cl-remove-if-not (lambda (rule)
                                    (string-match-p "^\\(?:integer\\|integral-part\\) ::= "
                                                    rule))
                                  (split-string actual "\n" t)))
               (reference-format-rules
                (cl-remove-if-not
                 (lambda (rule)
                   (string-match-p
                    "^\\(?:uuid\\|date\\|time\\|date-time\\|date-string\\|time-string\\|date-time-string\\) ::= "
                    rule))
                 (split-string reference "\n" t)))
               (actual-format-rules
                (cl-remove-if-not
                 (lambda (rule)
                   (string-match-p
                    "^\\(?:uuid\\|date\\|time\\|date-time\\|date-string\\|time-string\\|date-time-string\\) ::= "
                    rule))
                 (split-string actual "\n" t)))
               (reference-format-rules (sort reference-format-rules #'string<))
               (actual-format-rules (sort actual-format-rules #'string<))
               (primitive-re
                "^\\(?:space\\|value\\|object\\|array\\|boolean\\|decimal-part\\|integral-part\\|number\\|integer\\|char\\|string\\|null\\|uuid\\|date\\|time\\|date-time\\|date-string\\|time-string\\|date-time-string\\) ::= ")
               (reference-primitives
                (cl-remove-if-not (lambda (rule) (string-match-p primitive-re rule))
                                  (split-string reference "\n" t)))
               (primitive-names
                (mapcar (lambda (rule) (car (split-string rule " ::= ")))
                        reference-primitives))
               (actual-primitives
                (cl-remove-if-not
                 (lambda (rule)
                   (and (string-match-p primitive-re rule)
                        (member (car (split-string rule " ::= ")) primitive-names)))
                 (split-string actual "\n" t))))
          (setq count (1+ count))
          (unless (and (assoc (car fields) cases)
                       (if reference-error
                           (equal reference actual)
                         (and reference-line
                              (equal reference-line actual-line)
                              (equal reference-rules actual-rules)
                              (or (not (plist-get schema :format))
                                  (equal reference-format-rules actual-format-rules))
                              (or (not (equal (plist-get schema :type) "integer"))
                                  (equal reference-integer-rules actual-integer-rules))
                              (equal (sort reference-primitives #'string<)
                                     (sort actual-primitives #'string<)))))
            (setq mismatches (1+ mismatches))
            (princ (format "schema GBNF mismatch %s: %s / %s\n%S / %S\nformats %S / %S\nprimitives %S / %S\n"
                           (car fields) reference-line actual-line
                           reference-rules actual-rules
                           reference-format-rules actual-format-rules
                           (sort reference-primitives #'string<)
                           (sort actual-primitives #'string<)))))
        (forward-line 1))
    (and (= count 137) (= mismatches 0)))))

(defun nl-llm-toolcall-test-schema-random-reference-pass-p ()
  "Compare many varied schema grammars with deterministic b13726 outputs."
  (let ((seeds nil) (count 0) (mismatches 0)
        (rule-re "\\`\\(?:root\\|schema-wrapper\\(?:-[^ ]+\\)?\\|ref[^ ]+\\) ::= "))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/llama-b13726-schema-grammar-random.tsv")
      (goto-char (point-min))
      (while (not (eobp))
        (let* ((fields (split-string (buffer-substring-no-properties
                                      (line-beginning-position) (line-end-position)) "\t"))
               (name (car fields))
               (seed (car (split-string name "-")))
               (schema-json (nl-llm-toolcall-test-unhex (cadr fields)))
               (reference (nl-llm-toolcall-test-unhex (caddr fields)))
               (schema (json-parse-string schema-json :object-type 'plist
                                          :array-type 'list :null-object nil
                                          :false-object :false))
               (actual
                (condition-case error-data
                    (nl-llm-peg-grammar
                     (nl-llm-peg-schema (nl-llm-peg-json) "schema-wrapper" schema))
                  (error (concat "ERROR:" (error-message-string error-data)))))
               (reference-error (string-prefix-p "ERROR:" reference))
               (reference-rules
                (sort (cl-remove-if-not (lambda (line) (string-match-p rule-re line))
                                        (split-string reference "\n" t))
                      #'string<))
               (actual-rules
                (sort (cl-remove-if-not (lambda (line) (string-match-p rule-re line))
                                        (split-string actual "\n" t))
                      #'string<)))
          (cl-pushnew seed seeds :test #'equal)
          (setq count (1+ count))
          (unless (if reference-error
                      (equal reference actual)
                    (equal reference-rules actual-rules))
            (setq mismatches (1+ mismatches))
            (princ (format "schema random mismatch %s: %S / %S\n"
                           name reference-rules actual-rules))))
        (forward-line 1)))
    (setq seeds (nreverse seeds))
    (princ (format "reference randomized schema grammar seeds %s (%d cases)\n"
                   (mapconcat #'identity seeds ",") count))
    (and (= (length seeds) 16) (= count 320) (= mismatches 0))))

(defun nl-llm-toolcall-test-harmony-schema-random-reference-pass-p ()
  "Compare varied Harmony XML parameter schemas with b13726 GBNF outputs."
  (let ((seeds nil) (count 0) (mismatches 0)
        (prefix "harmony-xml-parameter-value-0"))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/llama-b13726-harmony-xml-schema-random.tsv")
      (goto-char (point-min))
      (while (not (eobp))
        (let* ((fields (split-string (buffer-substring-no-properties
                                      (line-beginning-position) (line-end-position)) "\t"))
               (schema-error-case (equal (car fields) "schema-error"))
               (seed (if schema-error-case "schema-error" (nth 1 fields)))
               (schema-json
                (nl-llm-toolcall-test-unhex
                 (if schema-error-case (nth 1 fields) (nth 3 fields))))
               (reference
                (nl-llm-toolcall-test-unhex
                 (if schema-error-case (nth 2 fields) (nth 4 fields))))
               (schema (json-parse-string schema-json :object-type 'plist
                                          :array-type 'list :null-object nil
                                          :false-object :false))
               (parameters
                (if schema-error-case
                    schema
                  (list :type "object" :properties (list :value schema))))
               (actual
                (condition-case error-data
                    (nl-llm-toolcall-grammar
                     (nl-llm-toolcall-parser
                      "<|constrain|>xml <rfl:parameter name=\"value\">"
                      (list :tools
                            (list (list :type "function"
                                        :function
                                        (list :name "random_schema_function"
                                              :parameters parameters))))))
                  (error (error-message-string error-data))))
               (reference-rules
                (and (not schema-error-case)
                     (sort (cl-remove-if-not
                            (lambda (line) (string-prefix-p prefix line))
                            (mapcar (lambda (line)
                                      (replace-regexp-in-string
                                       "harmony-xml-parameter-value-random" prefix line t t))
                                    (split-string reference "\n" t)))
                           #'string<)))
               (actual-rules
                (and (not schema-error-case)
                     (sort (cl-remove-if-not
                            (lambda (line) (string-prefix-p prefix line))
                            (split-string actual "\n" t))
                           #'string<))))
          (unless schema-error-case
            (cl-pushnew seed seeds :test #'equal))
          (setq count (1+ count))
          (unless (if schema-error-case
                      (equal reference actual)
                    (equal reference-rules actual-rules))
            (setq mismatches (1+ mismatches))
            (when (<= mismatches 8)
              (princ (format "Harmony XML schema mismatch seed=%s case=%s\n%s\n%s\n"
                             seed (nth 2 fields) reference-rules actual-rules)))))
        (forward-line 1)))
    (setq seeds (nreverse seeds))
    (princ (format "Harmony XML schema differential seeds %s (%d cases)\n"
                   (mapconcat #'identity seeds ",") count))
    (and (= (length seeds) 16) (= count 148) (= mismatches 0))))

(defun nl-llm-toolcall-test-run ()
  "Run the self-contained PEG and tool-call checks."
  (let* ((literal (nl-llm-peg-literal "abc"))
         (seq (nl-llm-peg-sequence (nl-llm-peg-literal "a")
                                   (nl-llm-peg-literal "bc")))
         (tagged (nl-llm-peg-tag "word" (nl-llm-peg-chars "a-z" 1 4)))
         (parser (nl-llm-toolcall-parser "<tool_call>" nil))
         (json-parser (nl-llm-toolcall-parser "function call" nil))
         (harmony-parser (nl-llm-toolcall-parser "<|assistant to=" nil))
         (python-parser (nl-llm-toolcall-parser "function call" '(:format python)))
         (marked-parser (nl-llm-toolcall-parser "[TOOL_CALLS]" nil)))
    (nl-llm-toolcall-test-check "PEG literal complete"
      (eq 'success (plist-get (nl-llm-peg-parse literal "abc") :status)))
    (nl-llm-toolcall-test-check "PEG literal partial prefix"
      (eq 'need-more (plist-get (nl-llm-peg-parse literal "ab" t) :status)))
    (nl-llm-toolcall-test-check "PEG literal partial mismatch"
      (eq 'fail (plist-get (nl-llm-peg-parse literal "ax" t) :status)))
    (nl-llm-toolcall-test-check "PEG choice preserves first pending branch"
      (eq 'need-more (plist-get
                      (nl-llm-peg-parse
                       (nl-llm-peg-choice (nl-llm-peg-literal "abcd")
                                          (nl-llm-peg-literal "ab")) "ab" t)
                      :status)))
    (nl-llm-toolcall-test-check "PEG sequence"
      (= 3 (plist-get (nl-llm-peg-parse seq "abc") :end)))
    (nl-llm-toolcall-test-check "PEG token set and negation"
      (and (eq 'success (plist-get
                         (nl-llm-peg-parse (nl-llm-peg-token-set '("red" "blue"))
                                          "blue") :status))
           (eq 'success (plist-get
                         (nl-llm-peg-parse (nl-llm-peg-token-set '("red") t)
                                          "blue") :status))))
    (nl-llm-toolcall-test-check "PEG token ID consumes one token piece"
      (and (eq 'success (plist-get
                         (nl-llm-peg-parse (nl-llm-peg-token-id 42) "abc xyz" nil nil
                                           [42 nil nil nil 8 nil nil]) :status))
           (= 4 (plist-get
                 (nl-llm-peg-parse (nl-llm-peg-token-id 42) "abc xyz" nil nil
                                   [42 nil nil nil 8 nil nil]) :end))))
    (nl-llm-toolcall-test-check "PEG token ID rejects another ID"
      (eq 'fail (plist-get
                 (nl-llm-peg-parse (nl-llm-peg-token-id 42) "abc" nil nil [7 nil nil])
                 :status)))
    (let ((nl-llm-peg-token-id-map '(("<special>" . 42))))
      (nl-llm-toolcall-test-check "PEG token text resolves host vocabulary ID"
        (and (eq 'success (plist-get
                           (nl-llm-peg-parse (nl-llm-peg-token "<special>") "piece text" nil nil
                                             [42 nil nil nil nil nil nil nil nil nil]) :status))
             (eq 'success (plist-get
                           (nl-llm-peg-parse (nl-llm-peg-token "ordinary") "ordinary") :status)))))
    (nl-llm-toolcall-test-check "PEG tagged node"
      (equal "word" (plist-get (car (plist-get (nl-llm-peg-parse tagged "hello!") :nodes)) :tag)))
    (nl-llm-toolcall-test-check "PEG through delimiter"
      (and (eq 'success (plist-get
                         (nl-llm-peg-parse
                          (nl-llm-peg-through (nl-llm-peg-until "!") "!")
                          "body!tail") :status))
           (= 5 (plist-get
                 (nl-llm-peg-parse
                  (nl-llm-peg-through (nl-llm-peg-until "!") "!")
                  "body!tail") :end))))
    (nl-llm-toolcall-test-check "PEG unordered fields"
      (eq 'success (plist-get
                    (nl-llm-peg-parse
                     (nl-llm-peg-permute (nl-llm-peg-literal "a=")
                                         (nl-llm-peg-literal "b="))
                     "b=a=") :status)))
    (let ((grammar (nl-llm-peg-grammar
                    (nl-llm-peg-permute (nl-llm-peg-literal "a")
                                        (nl-llm-peg-literal "b")))))
      (nl-llm-toolcall-test-check "PEG grammar emits permutation language"
        (and (string-match-p "^root ::= " grammar)
             (string-match-p "\\\"a\\\" \\\"b\\\"" grammar)
             (string-match-p "\\\"b\\\" \\\"a\\\"" grammar))))
    (nl-llm-toolcall-test-check "PEG grammar serializes until delimiter"
      (string-match-p "^until-[a-f0-9]+ ::= "
                      (nl-llm-peg-grammar (nl-llm-peg-until "</x>"))))
    (nl-llm-toolcall-test-check "PEG grammar preserves token IDs"
      (string-match-p "^root ::= <\\[42\\]>$"
                      (nl-llm-peg-grammar (nl-llm-peg-token-id 42))))
    (let* ((grammar (nl-llm-peg-grammar
                     (nl-llm-peg-until-one-of '("END" "STOP"))))
           (rules (mapcar #'car
                          (delq nil
                                (mapcar (lambda (line)
                                          (when (string-match "^\\([^ ]+\\) ::=" line)
                                            (cons (match-string 1 line) t)))
                                        (split-string grammar "\n" t)))))
           (root (car (split-string grammar "\n" t))))
      (nl-llm-toolcall-test-check "PEG grammar serializes until-one-of delimiters"
        (and (string-match-p "^root ::= until-[a-f0-9]+$" root)
             (string-match-p "^until-[a-f0-9]+ ::= until-[a-f0-9]+-0$" grammar)
             (= (length rules) (length (delete-dups (copy-sequence rules))))
             (string-match-p "until-[a-f0-9]+-" grammar))))
    (nl-llm-toolcall-test-check "PEG grammar serializes through delimiter"
      (string-match-p "until-[a-f0-9]+-0"
                      (nl-llm-peg-grammar
                       (nl-llm-peg-through (nl-llm-peg-until "!") "!"))))
    (nl-llm-toolcall-test-check "PEG through branches parse and serialize"
      (let ((rule (nl-llm-peg-through-branches
                   (nl-llm-peg-literal "a")
                   (list (list (nl-llm-peg-literal "!") (nl-llm-peg-literal "b"))
                         (list (nl-llm-peg-literal "?") (nl-llm-peg-literal "c"))))))
        (and (eq (plist-get (nl-llm-peg-parse rule "a!b") :status) 'success)
             (eq (plist-get (nl-llm-peg-parse rule "a?c") :status) 'success)
             (string-match-p "!" (nl-llm-peg-grammar rule))
             (string-match-p "?" (nl-llm-peg-grammar rule)))))
    (nl-llm-toolcall-test-check "PEG trigger words and lazy root grammar"
      (let* ((rule (nl-llm-peg-trigger-rule-start
                    "trigger-call"
                    (nl-llm-peg-choice (nl-llm-peg-literal "<call>")
                                       (nl-llm-peg-literal "<invoke>"))
                    (nl-llm-peg-literal "done")))
             (grammar (nl-llm-peg-grammar rule t)))
        (and (equal (nl-llm-peg-trigger-words rule) '("<call>" "<invoke>"))
             (string-match-p "^root ::= trigger$" grammar)
             (string-match-p "^trigger-call-rest ::= " grammar)
             (condition-case nil
                 (progn (nl-llm-peg-trigger-rule-start
                         "empty" (nl-llm-peg-optional (nl-llm-peg-literal "x"))
                         (nl-llm-peg-literal "y"))
                        nil)
               (error t)))))
    (nl-llm-toolcall-test-check "PEG schema wrapper preserves trigger start"
      (let* ((start (nl-llm-peg-schema (nl-llm-peg-literal "<wrapped>")
                                       "wrapped-start" '(:const "<wrapped>")))
             (rule (nl-llm-peg-trigger-rule-start
                    "wrapped-call" start (nl-llm-peg-literal "payload"))))
        (and (equal (nl-llm-peg-trigger-words rule) '("<wrapped>"))
             (eq 'success (plist-get (nl-llm-peg-parse rule "<wrapped>payload")
                                     :status)))))
    (nl-llm-toolcall-test-check "PEG duplicate trigger starts match b13726 rejection"
      (condition-case error-data
          (let ((first (nl-llm-peg-trigger-rule-start
                        "trigger-first" (nl-llm-peg-literal "<same>")
                        (nl-llm-peg-literal "first-rest")))
                (second (nl-llm-peg-trigger-rule-start
                         "trigger-second" (nl-llm-peg-literal "<same>")
                         (nl-llm-peg-literal "second-rest"))))
            (nl-llm-peg-grammar (nl-llm-peg-choice first second) t)
            nil)
        (error (string-match-p "Trigger rules share a start pattern"
                               (error-message-string error-data)))))
    (nl-llm-toolcall-test-check "PEG mixed scanning and plain triggers match b13726 rejection"
      (condition-case error-data
          (let ((plain (nl-llm-peg-trigger-rule "trigger-plain"
                                                (nl-llm-peg-literal "plain")))
                (scanning (nl-llm-peg-trigger-rule-start
                           "trigger-scanning" (nl-llm-peg-literal "<scan>")
                           (nl-llm-peg-literal "rest"))))
            (nl-llm-peg-grammar (nl-llm-peg-choice plain scanning) t)
            nil)
        (error (string-match-p "Trigger rule without a start in a scanning grammar"
                               (error-message-string error-data)))))
    (let* ((nl-llm-peg-token-id-map '(("<special>" . 42)))
           (rule (nl-llm-peg-trigger-rule-start
                  "token-call" (nl-llm-peg-token "<special>")
                  (nl-llm-peg-literal "done"))))
      (nl-llm-toolcall-test-check "PEG token trigger words retain registered spelling"
        (equal (nl-llm-peg-trigger-words rule) '("<special>"))))
    (nl-llm-toolcall-test-check "PEG grammar serializes negated character token set"
      (string-match-p "\\[\\^xy\\]"
                      (nl-llm-peg-grammar (nl-llm-peg-token-set '("x" "y") t))))
    (let ((count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-peg-lookahead-grammar.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((row (split-string (buffer-substring-no-properties
                                     (line-beginning-position) (line-end-position)) "\t"))
                 (parser (pcase (car row)
                           ("peek-sequence"
                            (nl-llm-peg-sequence (nl-llm-peg-peek (nl-llm-peg-literal "x"))
                                                 (nl-llm-peg-literal "x")))
                           ("not-sequence"
                            (nl-llm-peg-sequence (nl-llm-peg-negate (nl-llm-peg-literal "x"))
                                                 (nl-llm-peg-literal "y")))
                           ("lookahead-choice"
                            (nl-llm-peg-choice (nl-llm-peg-peek (nl-llm-peg-literal "x"))
                                               (nl-llm-peg-literal "a")))
                           ("until-close-bracket" (nl-llm-peg-until "]"))
                           ("token-not-set"
                            (nl-llm-peg-sequence
                             (nl-llm-peg-choice (nl-llm-peg-token-id 1)
                                                (nl-llm-peg-token-id 2))
                             (nl-llm-peg-token-not '(1 2)))))))
            (setq count (1+ count))
            (let ((expected (decode-coding-string
                             (nl-llm-toolcall-test-unhex (cadr row)) 'utf-8))
                  (actual (nl-llm-peg-grammar parser)))
              (unless (if (equal (car row) "until-close-bracket")
                          (and (string-match-p (regexp-quote "[^\\]]") expected)
                               (string-match-p (regexp-quote "[^\\]]") actual))
                        (equal (car (split-string expected "\n" t))
                               (car (split-string actual "\n" t))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1))))
      (nl-llm-toolcall-test-check
       (format "PEG b13726 lookahead grammar fixture (%d cases)" count)
       (and (= count 5) (= mismatches 0))))
    (nl-llm-toolcall-test-check "PEG token-not accepts another registered token"
      (and (eq 'success
               (plist-get (nl-llm-peg-parse (nl-llm-peg-token-not '(1 2)) "xy" nil 0
                                            [7 -1]) :status))
           (= 2 (plist-get (nl-llm-peg-parse (nl-llm-peg-token-not '(1 2)) "xy" nil 0
                                             [7 -1]) :end))))
    (nl-llm-toolcall-test-check "PEG token-not rejects excluded and ordinary text"
      (and (eq 'fail
               (plist-get (nl-llm-peg-parse (nl-llm-peg-token-not '(1 2)) "xy" nil 0
                                            [1 -1]) :status))
           (eq 'fail
               (plist-get (nl-llm-peg-parse (nl-llm-peg-token-not '(1 2)) "xy") :status))))
    (let* ((rule (nl-llm-peg-rule-ref "letters"))
           (_ (nl-llm-peg-define-rule
               rule (nl-llm-peg-choice
                     (nl-llm-peg-literal "a")
                     (nl-llm-peg-sequence (nl-llm-peg-literal "a") rule))))
           (grammar (nl-llm-peg-grammar rule)))
      (nl-llm-toolcall-test-check "PEG grammar resolves recursive rule references"
        (and (string-match-p "^root ::= letters" grammar)
             (string-match-p "^letters ::= " grammar))))
    (let ((rule (nl-llm-peg-rule-ref "letters")))
      (nl-llm-peg-define-rule
       rule (nl-llm-peg-choice
             (nl-llm-peg-sequence (nl-llm-peg-literal "a") rule)
             (nl-llm-peg-literal "a")))
      (nl-llm-toolcall-test-check "PEG recursive named rule"
        (eq 'success (plist-get (nl-llm-peg-parse rule "aaa") :status))))
    (nl-llm-toolcall-test-check "PEG repeat boundary"
      (= 4 (plist-get (nl-llm-peg-parse (nl-llm-peg-one-or-more
                                         (nl-llm-peg-chars "0-9")) "1234x") :end)))
    (let* ((input (make-string 150000 ?a))
           (result (nl-llm-peg-parse
                    (nl-llm-peg-repeat (nl-llm-peg-chars "a-z") 1 nil) input)))
      (nl-llm-toolcall-test-check "PEG cached character class scans 150,000 chars"
        (and (eq 'success (plist-get result :status))
             (= 150000 (plist-get result :end)))))
    (let* ((token (nl-llm-peg-tag 'item (nl-llm-peg-literal "x")))
           (input (make-string 5000 ?x))
           (repeat-result (nl-llm-peg-parse (nl-llm-peg-repeat token 5000 5000) input))
           (repeat-nodes (plist-get repeat-result :nodes))
           (sequence-result
            (nl-llm-peg-parse
             (apply #'nl-llm-peg-sequence (make-list 5000 token)) input))
           (sequence-nodes (plist-get sequence-result :nodes)))
      (nl-llm-toolcall-test-check "PEG repeat scales 5,000 tagged nodes"
        (and (= 5000 (length repeat-nodes))
             (= 4999 (plist-get (car (last repeat-nodes)) :start))))
      (nl-llm-toolcall-test-check "PEG sequence scales 5,000 tagged nodes"
        (and (= 5000 (length sequence-nodes))
             (= 4999 (plist-get (car (last sequence-nodes)) :start)))))
    (nl-llm-toolcall-test-check "PEG start/end"
      (and (eq 'success (plist-get (nl-llm-peg-parse
                                    (nl-llm-peg-sequence (nl-llm-peg-start)
                                                         (nl-llm-peg-literal "x")
                                                         (nl-llm-peg-end)) "x") :status))
           (eq 'fail (plist-get (nl-llm-peg-parse (nl-llm-peg-end) "x") :status))))
    (nl-llm-toolcall-test-check "PEG JSON object"
      (eq 'success (plist-get (nl-llm-peg-parse (nl-llm-peg-json)
                                                "{\"a\":[1,true,null]}") :status)))
    (let* ((result (nl-llm-peg-parse (nl-llm-peg-json) "{\"a\":1" t))
           (node (car (plist-get result :nodes))))
      (nl-llm-toolcall-test-check "PEG partial JSON keeps repaired root AST value"
        (and (eq 'need-more (plist-get result :status))
             (equal "json-value" (plist-get node :tag))
             (eq t (plist-get node :partial))
             (= 1 (plist-get (plist-get node :value) :a)))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "before <tool_call>search {\"q\":\"x\"}</tool_call> after" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "tagged call name" (equal "search" (plist-get call :name)))
      (nl-llm-toolcall-test-check "tagged call JSON arguments"
        (equal "x" (plist-get (plist-get call :arguments) :q)))
      (nl-llm-toolcall-test-check "tagged call content preserved"
        (equal "before  after" (plist-get result :content))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<tool_call>search {\"q\":\"</think> <tool_call>literal</tool_call>\"}</tool_call>" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "quoted close markers stay in tagged arguments"
        (and (equal "search" (plist-get call :name))
             (equal "</think> <tool_call>literal</tool_call>"
                    (plist-get (plist-get call :arguments) :q))
             (equal "" (plist-get result :reasoning)))))
    (let* ((row (with-temp-buffer
                  (insert-file-contents "test/fixtures/llama-b13726-lfm2.tsv")
                  (split-string (car (split-string (buffer-string) "\n" t)) "\t")))
           (lfm2 (nl-llm-toolcall-parser "<|tool_call_start|>" nil))
           (result (nl-llm-toolcall-parse lfm2 (car row) nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "LFM2 Python-style call matches b13726 parser"
        (and (eq (nl-llm-toolcall-parser-format lfm2) 'lfm2)
             (equal "success" (nth 1 row))
             (= (string-bytes (car row)) (string-to-number (nth 2 row)))
             (equal (nth 3 row) (plist-get call :name))
             (equal (nth 4 row) (json-serialize (plist-get call :arguments)))))
      (nl-llm-toolcall-test-check "LFM2 trigger and call-forcing grammar"
        (and (member "<|tool_call_start|>" (nl-llm-toolcall-trigger-words lfm2))
             (string-match-p "lfm2-list" (nl-llm-toolcall-grammar lfm2))))
      (let* ((parallel-row (split-string
                            (nth 1 (with-temp-buffer
                                     (insert-file-contents "test/fixtures/llama-b13726-lfm2.tsv")
                                     (split-string (buffer-string) "\n" t)))
                            "\t"))
             (parallel-result
              (nl-llm-toolcall-parse lfm2 (car parallel-row) nil))
             (calls (plist-get parallel-result :tool-calls)))
        (nl-llm-toolcall-test-check "LFM2 parallel calls match b13726 parser"
          (and (equal "success" (nth 1 parallel-row))
               (= (string-bytes (car parallel-row))
                  (string-to-number (nth 2 parallel-row)))
               (equal (nth 3 parallel-row)
                      (mapconcat (lambda (call) (plist-get call :name)) calls ","))
               (equal (nth 4 parallel-row)
                      (mapconcat (lambda (call)
                                   (json-serialize (plist-get call :arguments)))
                                 calls ";"))))))
      (let* ((rows (with-temp-buffer
                     (insert-file-contents "test/fixtures/llama-b13726-lfm2.tsv")
                     (split-string (buffer-string) "\n" t)))
             (lfm2 (nl-llm-toolcall-parser "<|tool_call_start|>" nil))
             (nested (mapcar (lambda (line)
                               (let* ((row (split-string line "\t"))
                                      (parsed (nl-llm-toolcall-parse lfm2 (car row) nil))
                                      (call (car (plist-get parsed :tool-calls))))
                                 (and (equal "success" (nth 1 row))
                                      (= (string-bytes (car row))
                                         (string-to-number (nth 2 row)))
                                      (equal (nth 3 row) (plist-get call :name))
                                      (equal (json-serialize (json-parse-string (nth 4 row)))
                                             (json-serialize (plist-get call :arguments))))))
                             (nthcdr 2 rows))))
        (nl-llm-toolcall-test-check "LFM2 nested Python and JSON literals match b13726"
          (and (= (length nested) 2) (not (memq nil nested)))))
    (let ((kimi (nl-llm-toolcall-parser
                 "<|tool_calls_section_begin|><|tool_call_begin|>" nil))
          (rows (with-temp-buffer
                  (insert-file-contents "test/fixtures/llama-b13726-kimi-k2.tsv")
                  (split-string (buffer-string) "\n" t))))
      (dolist (line rows)
        (let* ((expected (split-string line "\t"))
               (parsed (nl-llm-toolcall-parse kimi (car expected) nil))
               (calls (plist-get parsed :tool-calls))
               (expected-args (nth 5 expected)))
          (nl-llm-toolcall-test-check
           (if (= (length calls) 1) "Kimi K2 call and embedded function ID"
             "Kimi K2 parallel calls and IDs")
           (and (eq (nl-llm-toolcall-parser-format kimi) 'kimi-k2)
                (equal "success" (nth 1 expected))
                (= (string-bytes (car expected))
                   (string-to-number (nth 2 expected)))
                (equal (nth 3 expected)
                       (mapconcat (lambda (call) (plist-get call :name)) calls ","))
                (equal (nth 4 expected)
                       (mapconcat (lambda (call) (plist-get call :id)) calls ";"))
                (equal expected-args
                       (mapconcat (lambda (call) (plist-get call :arguments)) calls ";")))))))
    (let* ((kimi (nl-llm-toolcall-parser
                  "<|tool_calls_section_begin|><|tool_call_begin|>" nil))
           (text (concat "Hello"
                         "<|tool_call_begin|>functions.special_function:0"
                         "<|tool_call_argument_begin|>{\"arg1\": 1}"))
           (parsed (nl-llm-toolcall-parse kimi text nil))
           (call (car (plist-get parsed :tool-calls))))
      (nl-llm-toolcall-test-check "Kimi K2 optional section and call end markers"
        (and (equal (plist-get parsed :content) "Hello")
             (equal (plist-get call :id) "functions.special_function:0")
             (equal (plist-get call :arguments) "{\"arg1\": 1}")))
    (let* ((kimi (nl-llm-toolcall-parser
                  "<|tool_calls_section_begin|><|tool_call_begin|>" nil))
           (text (concat "<think>unfinished thought"
                         "<|tool_call_begin|>functions.special_function:0"
                         "<|tool_call_argument_begin|>{\"arg1\": "))
           (parsed (nl-llm-toolcall-parse kimi text t))
           (call (car (plist-get parsed :tool-calls))))
      (nl-llm-toolcall-test-check "Kimi K2 partial unclosed reasoning and JSON"
        (and (equal (plist-get parsed :content) "")
             (equal (plist-get parsed :reasoning) "unfinished thought")
             (equal (plist-get call :id) "functions.special_function:0")
             (equal (plist-get call :arguments) "{\"arg1\": ")))))
    (let* ((rows (with-temp-buffer
                   (insert-file-contents "test/fixtures/llama-b13726-dsml.tsv")
                   (split-string (buffer-string) "\n" t)))
           (expected (split-string (car rows) "\t"))
           (expected-partial (split-string (cadr rows) "\t"))
           (dsml (nl-llm-toolcall-parser "<｜DSML｜function_calls>" nil))
           (parsed (nl-llm-toolcall-parse dsml (car expected) nil))
           (call (car (plist-get parsed :tool-calls))))
      (nl-llm-toolcall-test-check "DSML call name and typed parameters"
        (and (equal "success" (nth 1 expected))
             (= (string-bytes (car expected)) (string-to-number (nth 2 expected)))
             (eq (nl-llm-toolcall-parser-format dsml) 'dsml)
             (equal (nth 5 expected) (plist-get call :name))
             (equal (nth 6 expected) (plist-get (plist-get call :arguments) :city))
             (= (string-to-number (nth 7 expected))
                (plist-get (plist-get call :arguments) :count))))
      (nl-llm-toolcall-test-check "DSML reasoning and block removal"
        (and (equal (nth 4 expected) (plist-get parsed :reasoning))
             (equal (nth 3 expected) (plist-get parsed :content))))
      (let* ((parallel-row (split-string (nth 2 rows) "\t"))
             (parallel-result (nl-llm-toolcall-parse dsml (car parallel-row) nil))
             (calls (plist-get parallel-result :tool-calls)))
        (nl-llm-toolcall-test-check "DSML parallel invokes from reference PEG case"
          (and (equal "success" (nth 1 parallel-row))
               (= (string-bytes (car parallel-row))
                  (string-to-number (nth 2 parallel-row)))
               (equal (nth 5 parallel-row)
                      (mapconcat (lambda (call) (plist-get call :name)) calls ","))
               (= 2 (length calls)))))
      (nl-llm-toolcall-test-check "DSML partial block withheld"
        (let ((partial (nl-llm-toolcall-parse
                        dsml (car expected-partial) t)))
          (and (equal "need-more" (nth 1 expected-partial))
               (equal (nth 3 expected-partial) (plist-get partial :content))
               (equal (nth 4 expected-partial) (plist-get partial :reasoning))
               (null (plist-get partial :tool-calls)))))
      (nl-llm-toolcall-test-check "DSML call-forcing grammar"
        (and (member "<｜DSML｜function_calls>"
                     (nl-llm-toolcall-trigger-words dsml))
             (string-match-p "DSML" (nl-llm-toolcall-grammar dsml)))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<tool_call><function=weather><parameter=city>Oslo</parameter><parameter=days>2</parameter></function></tool_call>" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "nested function tag name" (equal "weather" (plist-get call :name)))
      (nl-llm-toolcall-test-check "parameter tags become arguments"
        (and (equal "Oslo" (plist-get (plist-get call :arguments) :city))
             (= 2 (plist-get (plist-get call :arguments) :days)))))
    (let* ((tagged-parser (nl-llm-toolcall-parser "<function=" '(:format tagged)))
           (parameters
            (mapconcat (lambda (index)
                         (format "<parameter=p%04d>%d</parameter>" index index))
                       (number-sequence 0 4999) ""))
           (result (nl-llm-toolcall-parse
                    tagged-parser (concat "<function=many>" parameters "</function>") nil))
           (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "tagged parser scales a 5,000-parameter call"
        (and (= 10000 (length arguments))
             (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
             (equal :p4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<tool_call>typed<parameter=count>3</parameter><parameter=items>[1,2]</parameter></tool_call>" nil))
           (args (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "tagged integer and array argument types"
        (and (= 3 (plist-get args :count))
             (equal '(1 2) (plist-get args :items)))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<tool_call>quoted_unquoted<parameter=quoted>\"foo\"</parameter><parameter=unquoted>printf(\"foo\");</parameter></tool_call>" nil))
           (args (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "tagged quoted and unquoted strings retain delimiters"
        (and (equal "\"foo\"" (plist-get args :quoted))
             (equal "printf(\"foo\");" (plist-get args :unquoted)))))
    (let* ((tool-spec '((:type "function" :function (:name "run" :parameters (:type "object")))
                        (:type "function" :function (:name "runtime" :parameters (:type "object")))))
           (collision-parser (nl-llm-toolcall-parser
                              "tool call" (list :format 'tagged :tools tool-spec)))
           (result (nl-llm-toolcall-parse
                    collision-parser "<tool_call><function=runtime>{}</function></tool_call>" nil)))
      (nl-llm-toolcall-test-check "prefix-colliding tool names remain exact"
        (equal "runtime" (plist-get (car (plist-get result :tool-calls)) :name))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<tool_call><function=first>{\"x\":1}</function><function=second>{\"y\":2}</function></tool_call>" nil))
           (calls (plist-get result :tool-calls)))
      (nl-llm-toolcall-test-check "parallel nested function tags"
        (and (= 2 (length calls))
             (equal "first" (plist-get (car calls) :name))
             (= 2 (plist-get (plist-get (cadr calls) :arguments) :y)))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<tool_call>get_time<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "arg-key/value markers"
        (and (equal "get_time" (plist-get call :name))
             (equal "Paris" (plist-get (plist-get call :arguments) :city)))))
    (let* ((result (nl-llm-toolcall-parse
                    parser "<invoke name=\"get_time\"><city>Tokyo</city></invoke>" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "invoke name and child argument"
        (and (equal "get_time" (plist-get call :name))
             (equal "Tokyo" (plist-get (plist-get call :arguments) :city)))))
    (let* ((result (nl-llm-toolcall-parse
                    json-parser "{\"name\":\"lookup\",\"arguments\":{\"id\":4}}" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "JSON native name" (equal "lookup" (plist-get call :name)))
      (nl-llm-toolcall-test-check "JSON native argument" (= 4 (plist-get (plist-get call :arguments) :id))))
    (let* ((generic (nl-llm-toolcall-parser "unrecognized template" nil))
           (grammar (nl-llm-toolcall-grammar generic))
           (result (nl-llm-toolcall-parse
                    generic "{\"name\":\"lookup\",\"arguments\":{\"id\":4}}" nil)))
      (nl-llm-toolcall-test-check "generic JSON fallback exposes a call grammar"
        (and (eq 'generic (nl-llm-toolcall-parser-format generic))
             (equal '("{\"name\"" "{\"tool_calls\"")
                     (nl-llm-toolcall-trigger-words generic))
             (string-match-p "^root ::= " grammar)
             (equal "lookup"
                    (plist-get (car (plist-get result :tool-calls)) :name)))))
    (let* ((result (nl-llm-toolcall-parse
                    json-parser "{\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":2}\"}}]}" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "OpenAI wrapper id" (equal "c1" (plist-get call :id)))
      (nl-llm-toolcall-test-check "OpenAI wrapper decoded args"
        (= 2 (plist-get (plist-get call :arguments) :q))))
    (let* ((result (nl-llm-toolcall-parse
                    json-parser "{\"lookup\":{\"q\":\"x\"}}" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "function-key JSON name" (equal "lookup" (plist-get call :name)))
      (nl-llm-toolcall-test-check "function-key JSON args"
        (equal "x" (plist-get (plist-get call :arguments) :q))))
    (let* ((tool-spec '((:type "function" :function
                         (:name "lookup" :parameters (:type "object")))))
           (restricted (nl-llm-toolcall-parser
                        "function call" (list :format 'json :tools tool-spec)))
           (text "{\"name\":\"unknown\",\"arguments\":{}}")
           (result (nl-llm-toolcall-parse restricted text nil)))
      (nl-llm-toolcall-test-check "declared tools reject unknown names"
        (and (null (plist-get result :tool-calls))
             (equal text (plist-get result :content)))))
    (let* ((tool-spec
            '((:type "function" :function
               (:name "lookup" :parameters
                (:type "object" :required ("count" "mode")
                 :properties (:count (:type "integer" :minimum 1 :maximum 4)
                             :mode (:enum ("fast" "safe"))))))))
           (parser (nl-llm-toolcall-parser
                    "function call" (list :format 'json :tools tool-spec)))
           (valid (nl-llm-toolcall-parse
                   parser "{\"name\":\"lookup\",\"arguments\":{\"count\":2,\"mode\":\"fast\"}}" nil))
           (bad-bound (nl-llm-toolcall-parse
                       parser "{\"name\":\"lookup\",\"arguments\":{\"count\":5,\"mode\":\"fast\"}}" nil))
           (bad-enum (nl-llm-toolcall-parse
                      parser "{\"name\":\"lookup\",\"arguments\":{\"count\":2,\"mode\":\"slow\"}}" nil))
           (missing (nl-llm-toolcall-parse
                     parser "{\"name\":\"lookup\",\"arguments\":{\"count\":2}}" nil))
           (extra (nl-llm-toolcall-parse
                   parser "{\"name\":\"lookup\",\"arguments\":{\"count\":2,\"mode\":\"fast\",\"other\":true}}" nil)))
      (nl-llm-toolcall-test-check "schema metadata does not filter parsed arguments"
        (cl-every (lambda (result) (= 1 (length (plist-get result :tool-calls))))
                  (list valid bad-bound bad-enum missing extra)))
      (nl-llm-toolcall-test-check "schema additionalProperties true accepts extra key"
        (nl-llm-toolcall--schema-valid-p
         '(:known 1 :other :false)
         '(:type "object" :properties (:known (:type "integer"))
           :additionalProperties t)))
      (nl-llm-toolcall-test-check "schema objects allow extras by default"
        (nl-llm-toolcall--schema-valid-p
         '(:other 1) '(:type "object" :properties nil)))
      (nl-llm-toolcall-test-check "schema objects reject extras when explicitly closed"
        (not (nl-llm-toolcall--schema-valid-p
              '(:other 1) '(:type "object" :properties nil :additionalProperties :false))))
      (nl-llm-toolcall-test-check "schema validates array items and length bounds"
        (and (nl-llm-toolcall--schema-valid-p
              '("a" "b") '(:type "array" :items (:type "string") :minItems 2 :maxItems 3))
             (not (nl-llm-toolcall--schema-valid-p
                   '("a" 2) '(:type "array" :items (:type "string")))))))
    (nl-llm-toolcall-test-check "b13726 schema wrapper parse fixture (6 cases)"
      (nl-llm-toolcall-test-schema-reference-pass-p))
    (nl-llm-toolcall-test-check "b13726 schema const/enum/type/union GBNF fixture (137 cases)"
      (nl-llm-toolcall-test-schema-grammar-reference-pass-p))
    (nl-llm-toolcall-test-check "b13726 randomized schema grammar differential"
        (nl-llm-toolcall-test-schema-random-reference-pass-p))
      (nl-llm-toolcall-test-check "b13726 Harmony XML randomized schema differential"
        (nl-llm-toolcall-test-harmony-schema-random-reference-pass-p))
    (let* ((selected (nl-llm-toolcall-parser
                      "function call" '(:format json :tool-choice "lookup")))
           (result (nl-llm-toolcall-parse
                    selected "{\"name\":\"other\",\"arguments\":{}}" nil)))
      (nl-llm-toolcall-test-check "named tool choice filters other calls"
        (null (plist-get result :tool-calls))))
    (let* ((disabled (nl-llm-toolcall-parser
                      "function call" '(:format json :tool-choice :none)))
           (text "{\"name\":\"lookup\",\"arguments\":{}}")
           (result (nl-llm-toolcall-parse disabled text nil)))
      (nl-llm-toolcall-test-check "tool choice none preserves JSON"
        (and (null (plist-get result :tool-calls))
             (equal text (plist-get result :content)))))
    (let* ((serial (nl-llm-toolcall-parser
                    "function call" '(:format json :parallel-tool-calls nil)))
           (result (nl-llm-toolcall-parse
                    serial "[{\"name\":\"one\",\"arguments\":{}},{\"name\":\"two\",\"arguments\":{}}]" nil)))
      (nl-llm-toolcall-test-check "parallel calls disabled limits count"
        (= 1 (length (plist-get result :tool-calls)))))
    (nl-llm-toolcall-test-check "all format grammars force declared calls"
      (cl-every
       (lambda (format)
         (let* ((parser (nl-llm-toolcall-parser
                         "tool call" (list :format format :tools
                                            '((:type "function" :function
                                               (:name "lookup" :parameters (:type "object")))))))
                (grammar (nl-llm-toolcall-grammar parser)))
           (and (string-match-p "^root ::= " grammar)
                (string-match-p "name ::= \\\"lookup\\\"" grammar)
                (nl-llm-toolcall-trigger-words parser))))
       '(tagged harmony qwen3 qwen3-coder python lfm2 kimi-k2 json marked-json command7)))
    (let* ((tool-spec '((:type "function" :function
                        (:name "weather" :parameters
                         (:type "object" :properties
                          (:city (:type "string") :days (:type "integer")))))))
           (qwen (nl-llm-toolcall-parser
                  "<tool_call><function=weather><parameter=city>" (list :tools tool-spec)))
           (grammar (nl-llm-toolcall-grammar qwen))
           (result (nl-llm-toolcall-parse
                    qwen "<tool_call><function=weather><parameter=city>\"Oslo\"</parameter><parameter=days>2</parameter></function></tool_call>" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Qwen3 coder format and schema grammar"
        (and (eq 'qwen3-coder (nl-llm-toolcall-parser-format qwen))
             (string-match-p "parameter-name ::= \\\"city\\\" | \\\"days\\\"" grammar)
             (equal "\"Oslo\"" (plist-get (plist-get call :arguments) :city))
             (= 2 (plist-get (plist-get call :arguments) :days)))))
    (let* ((qwen (nl-llm-toolcall-parser "<tool_call>" nil))
           (result (nl-llm-toolcall-parse
                    qwen "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>" nil))
           (call (car (plist-get result :tool-calls)))
           (grammar (nl-llm-toolcall-grammar qwen)))
      (nl-llm-toolcall-test-check "Qwen3 JSON wrapper grammar and parsing"
        (and (eq 'qwen3 (nl-llm-toolcall-parser-format qwen))
             (string-match-p "json-call ::= " grammar)
             (equal "lookup" (plist-get call :name))
             (equal "x" (plist-get (plist-get call :arguments) :q)))))
    (let* ((result (nl-llm-toolcall-parse
                    harmony-parser "<|assistant to=python|>{\"code\":\"x\"}<|call|>" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Harmony call name" (equal "python" (plist-get call :name)))
      (nl-llm-toolcall-test-check "Harmony call argument"
        (equal "x" (plist-get (plist-get call :arguments) :code))))
    (let* ((gpt-oss (nl-llm-toolcall-parser
                     "<|start|>assistant to=functions.<|channel|>" nil))
           (text " to=functions.special_function<|channel|>analysis<|message|>{\"arg1\": 1}")
           (result (nl-llm-toolcall-parse gpt-oss text nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "GPT-OSS recipient in role header"
        (and (eq 'harmony (nl-llm-toolcall-parser-format gpt-oss))
             (equal "" (plist-get result :content))
             (equal "" (plist-get call :id))
             (equal "special_function" (plist-get call :name))
             (= 1 (plist-get (plist-get call :arguments) :arg1))))
      (nl-llm-toolcall-test-check "GPT-OSS recipient in channel header"
        (let* ((parsed (nl-llm-toolcall-parse
                        gpt-oss
                        "<|channel|>analysis to=functions.special_function<|message|>{\"arg1\": 1}"
                        nil))
               (channel-call (car (plist-get parsed :tool-calls))))
          (and (equal "" (plist-get parsed :content))
               (equal "special_function" (plist-get channel-call :name)))))
      (nl-llm-toolcall-test-check "GPT-OSS forcing grammar has both header orders"
        (and (string-match-p "gpt-oss-role ::= " (nl-llm-toolcall-grammar gpt-oss))
             (string-match-p "gpt-oss-channel ::= " (nl-llm-toolcall-grammar gpt-oss)))))
    (let* ((result (nl-llm-toolcall-parse
                    python-parser "search(query='cats', page=2)" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Python call name" (equal "search" (plist-get call :name)))
      (nl-llm-toolcall-test-check "Python string argument"
        (equal "cats" (plist-get (plist-get call :arguments) :query)))
      (nl-llm-toolcall-test-check "Python integer argument"
        (= 2 (plist-get (plist-get call :arguments) :page))))
    (let* ((arguments-text
            (mapconcat (lambda (index) (format "k%04d=%d" index index))
                       (number-sequence 0 4999) ","))
           (result (nl-llm-toolcall-parse python-parser
                                          (concat "large(" arguments-text ")") nil))
           (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "Python parser scales a 5,000-parameter call"
        (and (= 10000 (length arguments))
             (equal :k0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
             (equal :k4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
    (let ((path (expand-file-name "fixtures/llama-b13726-python-json-normalization.tsv"
                                  (file-name-directory (or load-file-name buffer-file-name))))
          (count 0) (mismatches 0) seeds)
      (when (file-readable-p path)
        (with-temp-buffer
          (insert-file-contents path)
          (goto-char (point-min))
          (while (not (eobp))
            (let ((line (buffer-substring-no-properties
                         (line-beginning-position) (line-end-position))))
              (when (string-match "^# seeds=\\(.+\\)$" line)
                (setq seeds (match-string 1 line)))
              (let ((fields (split-string line "\t")))
              (when (= (length fields) 2)
                (setq count (1+ count))
                (unless (equal (nl-llm-toolcall--python-json-text
                                (nl-llm-toolcall-test-unhex (car fields)))
                               (nl-llm-toolcall-test-unhex (cadr fields)))
                  (setq mismatches (1+ mismatches)))))
            (forward-line 1)))))
      (nl-llm-toolcall-test-check
       (format "b13726 Python quote normalization seeds %s (%d cases)"
               (or seeds "missing") count)
       (and (= count 1031) (= mismatches 0))))
    (let* ((result (nl-llm-toolcall-parse
                    marked-parser "[TOOL_CALLS]lookup[CALL_ID]abc[ARGS]{\"q\":3}" nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "marker call id" (equal "abc" (plist-get call :id)))
      (nl-llm-toolcall-test-check "marker call args"
        (= 3 (plist-get (plist-get call :arguments) :q))))
    (let* ((mistral (nl-llm-toolcall-parser "[TOOL_CALLS]" nil))
           (text (concat "[TOOL_CALLS][{\"name\": \"special_function\", "
                         "\"arguments\": {\"arg1\": 1}, \"id\": \"123456789\"}]"))
           (result (nl-llm-toolcall-parse mistral text nil))
           (call (car (plist-get result :tool-calls)))
           (fields (with-temp-buffer
                     (insert-file-contents "test/fixtures/llama-b13726-mistral-json-tools.tsv")
                     (split-string (buffer-string) "\t"))))
      (nl-llm-toolcall-test-check "Mistral marked JSON array matches b13726 fixture"
        (and (equal "success" (nth 0 fields))
             (= 1 (string-to-number (nth 3 fields)))
             (equal (nth 4 fields) (plist-get call :id))
             (equal (nth 5 fields) (plist-get call :name))
             (= 1 (plist-get (plist-get call :arguments) :arg1))))
      (nl-llm-toolcall-test-check "Mistral marked JSON trigger grammar"
        (and (eq 'marked-json (nl-llm-toolcall-parser-format mistral))
             (member "[TOOL_CALLS]" (nl-llm-toolcall-trigger-words mistral))
             (string-match-p "object (ws" (nl-llm-toolcall-grammar mistral)))))
    (let* ((command7 (nl-llm-toolcall-parser
                      "Command7 <|START_ACTION|>" '(:format command7)))
           (result (nl-llm-toolcall-parse
                    command7
                    "<|START_THINKING|>think<|END_THINKING|><|START_ACTION|>[{\"tool_call_id\":\"call_0\",\"tool_name\":\"plan_trip\",\"parameters\":{\"days\":14}}]<|END_ACTION|>"
                    nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Command7 call identity and arguments"
        (and (equal "call_0" (plist-get call :id))
             (equal "plan_trip" (plist-get call :name))
             (= 14 (plist-get (plist-get call :arguments) :days))))
      (nl-llm-toolcall-test-check "Command7 reasoning and action removed"
        (and (equal "think" (plist-get result :reasoning))
             (equal "" (plist-get result :content)))))
    (let* ((command7 (nl-llm-toolcall-parser "Command7 <|START_ACTION|>" '(:format command7)))
           (result (nl-llm-toolcall-parse
                    command7
                    "<|START_ACTION|>[{\"tool_call_id\":\"0\",\"tool_name\":\"special_function\",\"parameters\":{\"arg1\":1}},{\"tool_call_id\":\"1\",\"tool_name\":\"special_function\",\"parameters\":{\"arg1\":2}}]<|END_ACTION|>"
                    nil))
           (calls (plist-get result :tool-calls)))
      (nl-llm-toolcall-test-check "Command7 parallel action array preserves every call"
        (and (= 2 (length calls))
             (equal "0" (plist-get (car calls) :id))
             (equal "1" (plist-get (cadr calls) :id))
             (= 1 (plist-get (plist-get (car calls) :arguments) :arg1))
             (= 2 (plist-get (plist-get (cadr calls) :arguments) :arg1)))))
    (let* ((cohere (nl-llm-toolcall-parser "Action:\n```json" nil))
           (text (concat "Action:\n```json\n"
                         "[{\"tool_name\": \"special_function\", \"parameters\": {\"arg1\": 1}}]\n"
                         "```") )
           (result (nl-llm-toolcall-parse cohere text nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Cohere markdown action block matches test-chat.cpp"
        (and (eq 'cohere-markdown (nl-llm-toolcall-parser-format cohere))
             (equal "" (plist-get call :id))
             (equal "special_function" (plist-get call :name))
             (= 1 (plist-get (plist-get call :arguments) :arg1))
             (equal "" (plist-get result :content))))
      (nl-llm-toolcall-test-check "Cohere markdown trigger and grammar"
        (and (member "Action:" (nl-llm-toolcall-trigger-words cohere))
             (string-match-p "cohere-array ::= " (nl-llm-toolcall-grammar cohere))))
      (let* ((fields (with-temp-buffer
                       (insert-file-contents "test/fixtures/llama-b13726-cohere-markdown.tsv")
                       (split-string (buffer-string) "\t")))
             (expected-arguments (json-parse-string (nth 6 fields) :object-type 'plist
                                                    :array-type 'list))
             (actual-arguments (plist-get call :arguments)))
        (nl-llm-toolcall-test-check "Cohere markdown fields match b13726 fixture"
          (and (equal "success" (nth 0 fields))
               (equal (nth 2 fields) (plist-get result :content))
               (= 1 (string-to-number (nth 3 fields)))
               (equal (nth 4 fields) (plist-get call :id))
               (equal (nth 5 fields) (plist-get call :name))
               (equal expected-arguments actual-arguments)))))
    (let* ((cohere2 (nl-llm-toolcall-parser "<|START_TEXT|><|START_ACTION|>" nil))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-cohere2moe.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string
                         (nl-llm-toolcall-test-unhex (nth 0 fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse cohere2 input nil)))
            (setq count (1+ count))
            (let ((expected-count (if (> (length fields) 4)
                                      (string-to-number (nth 4 fields)) 0))
                  (calls (plist-get actual :tool-calls)))
              (unless (and (equal (nth 1 fields) "success")
                           (equal (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)
                                  (plist-get actual :content))
                           (equal (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)
                                  (plist-get actual :reasoning))
                           (= expected-count (length calls))
                           (cl-loop for call-index from 0 below expected-count
                                    for field-index = (+ 5 (* call-index 3))
                                    for call = (nth call-index calls)
                                    always (and (equal (nth field-index fields)
                                                       (plist-get call :id))
                                                (equal (nth (1+ field-index) fields)
                                                       (plist-get call :name))
                                                (equal (json-parse-string
                                                        (nth (+ field-index 2) fields)
                                                        :object-type 'plist :array-type 'list
                                                        :null-object nil :false-object :false)
                                                       (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1))))
      (nl-llm-toolcall-test-check
       (format "Cohere2 MoE content/reasoning/actions match b13726 (%d cases)" count)
       (and (eq 'cohere2moe (nl-llm-toolcall-parser-format cohere2))
            (= count 4) (= mismatches 0))))
    (let* ((cohere2 (nl-llm-toolcall-parser "<|START_TEXT|><|START_ACTION|>" nil))
           (fixture-lines (with-temp-buffer
                            (insert-file-contents "test/fixtures/llama-b13726-cohere2moe.tsv")
                            (split-string (buffer-string) "\n" t)))
           (stream (decode-coding-string
                    (nl-llm-toolcall-test-unhex
                     (car (split-string (car (last fixture-lines)) "\t"))) 'utf-8))
           (content "") (reasoning "")
           (ids (make-hash-table :test #'eql))
           (names (make-hash-table :test #'eql))
           (arguments (make-hash-table :test #'eql))
           (previous (nl-llm-toolcall-parse cohere2 "" t)) (index 1))
      (while (<= index (length stream))
        (let* ((current (nl-llm-toolcall-parse cohere2 (substring stream 0 index)
                                               (< index (length stream))))
               (delta (nl-llm-toolcall-delta previous current)))
          (setq content (concat content (plist-get delta :content))
                reasoning (concat reasoning (plist-get delta :reasoning)))
          (dolist (call (plist-get delta :tool-calls))
            (let ((at (plist-get call :index)))
              (when (plist-get call :id) (puthash at (plist-get call :id) ids))
              (when (plist-get call :name)
                (puthash at (concat (gethash at names "") (plist-get call :name)) names))
              (puthash at (concat (gethash at arguments "")
                                  (plist-get call :arguments)) arguments)))
          (setq previous current index (1+ index))))
      (let* ((final (nl-llm-toolcall-parse cohere2 stream nil))
             (calls (plist-get final :tool-calls)))
        (nl-llm-toolcall-test-check "CoHere2 every-prefix stream deltas reconstruct parallel calls"
          (and (equal content (plist-get final :content))
               (equal reasoning (plist-get final :reasoning))
               (= (length calls) (hash-table-count ids))
               (cl-loop for call in calls for at from 0
                        always (and (equal (plist-get call :id) (gethash at ids))
                                    (equal (plist-get call :name) (gethash at names))
                                    (equal (plist-get call :arguments)
                                           (json-parse-string (gethash at arguments)
                                                              :object-type 'plist
                                                              :array-type 'list))))))))
    (let* ((muse (nl-llm-toolcall-parser
                  "<atem:function_calls><|eom|>"
                  '(:tools ((:function (:name "special_function"
                                      :parameters (:type "object"
                                                   :properties (:arg1 (:type "integer")
                                                                 :arg2 (:type "integer")
                                                                 :arg3 (:type "integer")
                                                                 :arg4 (:type "integer")))))
                            (:function (:name "odd name"
                                      :parameters (:type "object"
                                                   :properties (:arg1 (:type "integer")
                                                                 :arg2 (:type "integer")
                                                                 :arg3 (:type "integer")
                                                                 :arg4 (:type "integer")))))
                            (:function (:name "東京"
                                      :parameters (:type "object"
                                                   :properties (:arg1 (:type "integer")
                                                                 :arg2 (:type "integer")
                                                                 :arg3 (:type "integer")
                                                                 :arg4 (:type "integer")))))))))
           (count 0) (mismatches 0) (seeds nil))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-muse.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (random-case (equal (car fields) "random"))
                 (input-index (if random-case 3 0))
                 (status-index (if random-case 4 1))
                 (content-index (if random-case 5 2))
                 (reasoning-index (if random-case 6 3))
                 (count-index (if random-case 7 4))
                 (call-index-start (if random-case 8 5))
                 (input (decode-coding-string
                         (nl-llm-toolcall-test-unhex (nth input-index fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse muse input nil)))
            (when random-case (cl-pushnew (nth 1 fields) seeds :test #'equal))
            (setq count (1+ count))
            (let ((expected-count (if (> (length fields) count-index)
                                      (string-to-number (nth count-index fields)) 0))
                  (calls (plist-get actual :tool-calls)))
              (unless (and (equal (nth status-index fields) "success")
                           (equal (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth content-index fields)) 'utf-8)
                                  (plist-get actual :content))
                           (equal (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth reasoning-index fields)) 'utf-8)
                                  (plist-get actual :reasoning))
                           (= expected-count (length calls))
                           (cl-loop for call-index from 0 below expected-count
                                    for field-index = (+ call-index-start (* call-index 3))
                                    for call = (nth call-index calls)
                                    always (and (equal (nth field-index fields)
                                                       (plist-get call :id))
                                                (equal (nth (1+ field-index) fields)
                                                       (plist-get call :name))
                                                (equal (json-parse-string
                                                        (nth (+ field-index 2) fields)
                                                        :object-type 'plist :array-type 'list
                                                        :null-object nil :false-object :false)
                                                       (plist-get call :arguments)))))
                (setq mismatches (1+ mismatches))
                (when random-case
                  (princ (format "Muse mismatch seed=%s case=%s expected-calls=%S actual-calls=%S\n"
                                 (nth 1 fields) (nth 2 fields)
                                 (nthcdr call-index-start fields)
                                 calls)))))
          (forward-line 1))))
      (nl-llm-toolcall-test-check
       (format "Muse content/reasoning and seeded calls match b13726 (%d cases)" count)
       (and (eq 'muse (nl-llm-toolcall-parser-format muse))
            (= count 200) (= (length seeds) 12) (= mismatches 0))))
    (let* ((parser
            (nl-llm-toolcall-parser
             "<atem:function_calls>"
             '(:format muse :tools ((:name "many" :parameters (:type "object"))))))
           (parameters
            (mapconcat (lambda (index)
                         (format "<atem:parameter name=\"p%04d\">%d</atem:parameter>"
                                 index index))
                       (number-sequence 0 9999) ""))
           (text (concat "<|start|>assistant to=many<|message|>"
                         "<atem:function_calls><atem:invoke name=\"many\">"
                         parameters "</atem:invoke></atem:function_calls>"))
           (result (nl-llm-toolcall-parse parser text nil))
           (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "Muse scales a 10,000-parameter call"
        (and (= 20000 (length arguments))
             (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
             (equal :p9999 (nth 19998 arguments)) (= 9999 (nth 19999 arguments)))))
    (let ((grammar (nl-llm-toolcall-grammar
                    (nl-llm-toolcall-parser "<atem:function_calls><|eom|>" nil))))
      (nl-llm-toolcall-test-check "Muse call-forcing grammar uses recipient and ATEM calls"
        (and (string-match-p (regexp-quote "muse-invoke ::= ") grammar)
             (string-match-p (regexp-quote " to=") grammar)
             (string-match-p (regexp-quote "<atem:function_calls>") grammar)
             (string-match-p (regexp-quote "<atem:invoke name=") grammar)
             (string-match-p (regexp-quote "<atem:parameter name=") grammar))))
    (let* ((tools (list
                   (list :function (list :name "empty_args" :parameters
                                         (list :type "object" :properties nil)))
                   (list :function (list :name "typed" :parameters
                                         (list :type "object" :properties
                                               (list :count (list :type "integer")))))
                   (list :function (list :name "html" :parameters
                                         (list :type "object" :properties
                                               (list :markup (list :type "string")))))))
           (mini (nl-llm-toolcall-parser
                  "Tool usage guidelines: <function name=\"x\"><param name=\"y\">"
                  (list :tools tools)))
           (path "test/fixtures/llama-b13726-minicpm5.tsv")
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents path)
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse mini input nil))
                 (call (car (plist-get actual :tool-calls)))
                 (expected (json-parse-string (nth 4 fields) :object-type 'plist
                                              :array-type 'list))
                 (arguments (plist-get call :arguments)))
            (setq count (1+ count))
            (unless (and (equal "success" (nth 1 fields))
                         (equal (nth 2 fields) (plist-get actual :content))
                         (equal (nth 3 fields) (plist-get call :name))
                         (equal expected arguments))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "MiniCPM5 XML calls match b13726 fixture (%d cases)" count)
       (and (eq 'minicpm5 (nl-llm-toolcall-parser-format mini))
            (= count 3) (= mismatches 0)
            (member "<function" (nl-llm-toolcall-trigger-words mini))
            (string-match-p "minicpm-param ::= " (nl-llm-toolcall-grammar mini))))
      (let* ((text "<function name=\"typed\"><param name=\"count\">17</param></function>")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (arguments "") (i 1))
        (while (<= i (length text))
          (let* ((current (nl-llm-toolcall-parse mini (substring text 0 i) (< i (length text))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse mini text nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "MiniCPM5 all-prefix deltas sum to reference call"
            (and call (equal arguments (json-serialize (plist-get call :arguments))))))))
    (let* ((parser
            (nl-llm-toolcall-parser
             "<function name="
             '(:format minicpm5 :tools ((:name "many" :parameters (:type "object"))))))
           (parameters
            (mapconcat (lambda (index)
                         (format "<param name=\"p%04d\">%d</param>" index index))
                       (number-sequence 0 999) ""))
           (text (concat "<function name=\"many\">" parameters "</function>"))
           (result (nl-llm-toolcall-parse parser text nil))
           (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "MiniCPM5 scales a 1,000-parameter call"
        (and (= 2000 (length arguments))
             (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
             (equal :p0999 (nth 1998 arguments)) (= 999 (nth 1999 arguments)))))
    (let* ((tools (list (list :function (list :name "special_function" :parameters
                                               (list :type "object" :properties
                                                     (list :arg1 (list :type "integer")))))))
           (giga (nl-llm-toolcall-parser
                  "<|role_sep|><|message_sep|>" (list :tools tools)))
           (path "test/fixtures/llama-b13726-gigachat-v3.tsv")
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents path)
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse giga input nil))
                 (call (car (plist-get actual :tool-calls)))
                 (expected-content (decode-coding-string
                                    (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (has-call (> (length fields) 3))
                 (expected-arguments (and has-call
                                          (json-parse-string (nth 4 fields)
                                                             :object-type 'plist :array-type 'list))))
            (setq count (1+ count))
            (unless (and (equal "success" (nth 1 fields))
                         (equal expected-content (plist-get actual :content))
                         (if has-call
                             (and (equal "special_function" (plist-get call :name))
                                  (equal expected-arguments (plist-get call :arguments)))
                           (null call)))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "GigaChat v3 headers and calls match b13726 (%d cases)" count)
       (and (eq 'gigachat-v3 (nl-llm-toolcall-parser-format giga))
            (= count 3) (= mismatches 0)
            (member "<|message_sep|>\n\nfunction call<|role_sep|>\n"
                    (nl-llm-toolcall-trigger-words giga))
            (string-match-p "function call" (nl-llm-toolcall-grammar giga)))))
    (let* ((tools (list
                   (list :function (list :name "special_function" :parameters
                                         (list :type "object" :properties
                                               (list :arg1 (list :type "integer")))))
                   (list :function (list :name "python" :parameters
                                         (list :type "object" :properties
                                               (list :code (list :type "string")))))))
           (apertus (nl-llm-toolcall-parser "<|assistant_start|><|tools_prefix|><|inner_prefix|>"
                                            (list :tools tools :parallel-tool-calls t)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-apertus.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse apertus input nil))
                 (calls (plist-get actual :tool-calls))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (if (equal "-" (nth 3 fields)) ""
                              (decode-coding-string
                               (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
                 (expected-calls nil)
                 (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls)
                  count (1+ count))
            (unless (and (equal "success" (nth 1 fields))
                         (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length calls))
                         (cl-every (lambda (pair)
                                     (let ((call (nth (cl-position pair expected-calls
                                                                   :test #'equal) calls)))
                                       (and (equal (car pair) (plist-get call :name))
                                            (equal (cdr pair) (plist-get call :arguments)))))
                                   expected-calls))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Apertus 1.5 blocks match b13726 (%d cases)" count)
       (and (eq 'apertus (nl-llm-toolcall-parser-format apertus))
            (= count 4) (= mismatches 0)
            (member "<|tools_prefix|>" (nl-llm-toolcall-trigger-words apertus))
            (string-match-p "apertus-call ::= " (nl-llm-toolcall-grammar apertus))))
      (let* ((partial-text "<|tools_prefix|>[{\"special_function\": {\"arg1\": ")
             (result (nl-llm-toolcall-parse apertus partial-text t))
             (call (car (plist-get result :tool-calls))))
        (nl-llm-toolcall-test-check "Apertus partial JSON keeps reference argument prefix"
          (and call (equal "special_function" (plist-get call :name))
               (equal "{\"arg1\": " (plist-get call :arguments))
               (equal "" (plist-get result :content))))))
    (let* ((tools (list (list :function (list :name "special_function" :parameters
                                               (list :type "object" :properties
                                                     (list :arg1 (list :type "integer")))))))
           (inkling (nl-llm-toolcall-parser "<|content_invoke_tool_json|>"
                                            (list :tools tools :parallel-tool-calls t)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-inkling.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse inkling input nil))
                 (calls (plist-get actual :tool-calls))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil)
                 (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal "success" (nth 1 fields))
                         (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length calls))
                         (cl-loop for expected in expected-calls
                                  for call in calls
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches)))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Inkling text, reasoning and calls match b13726 (%d cases)" count)
       (and (eq 'inkling (nl-llm-toolcall-parser-format inkling))
            (= count 5) (= mismatches 0)
            (member "<|content_invoke_tool_json|>" (nl-llm-toolcall-trigger-words inkling))
            (string-match-p "inkling-call ::= " (nl-llm-toolcall-grammar inkling))))
      (let* ((plain "<|message_model|><|content_thinking|>I'm thinking<|end_message|><|message_model|><|content_text|>Hello<|end_message|>")
             (no-reason (nl-llm-toolcall-parser "<|content_invoke_tool_json|>" '(:reasoning-format none)))
             (result (nl-llm-toolcall-parse no-reason plain nil)))
        (nl-llm-toolcall-test-check "Inkling non-reasoning mode preserves thinking and removes text end"
          (and (equal "<|content_thinking|>I'm thinking<|end_message|>Hello" (plist-get result :content))
               (equal "" (plist-get result :reasoning)))))
      (let* ((unknown "<|message_model|>unknown_tool<|content_invoke_tool_json|>{\"name\":\"unknown_tool\",\"args\":{\"x\":1}}<|end_message|>")
             (result (nl-llm-toolcall-parse inkling unknown nil)))
        (nl-llm-toolcall-test-check "Inkling automatic choice keeps unknown JSON tool name"
          (equal "unknown_tool" (plist-get (car (plist-get result :tool-calls)) :name))))
      (let* ((required (nl-llm-toolcall-parser "<|content_invoke_tool_json|>"
                                               (list :tools tools :tool-choice 'required)))
             (input "<|message_model|>special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{\"arg1\":1}}<|end_message|>")
             (result (nl-llm-toolcall-parse required input nil)))
        (nl-llm-toolcall-test-check "Inkling required choice accepts declared JSON name"
          (equal "special_function" (plist-get (car (plist-get result :tool-calls)) :name))))
      (let* ((disabled (nl-llm-toolcall-parser "<|content_invoke_tool_json|>"
                                               '(:tools ((:function (:name "special_function"))) :tool-choice none)))
             (result (nl-llm-toolcall-parse disabled
                                            "<|message_model|>special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{}}<|end_message|>" nil)))
        (nl-llm-toolcall-test-check "Inkling tool choice none disables calls"
          (null (plist-get result :tool-calls)))))
      (let* ((stream "<|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>go<|end_message|><|message_model|>special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{\"arg1\":1}}<|end_message|>")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length stream))
          (let* ((current (nl-llm-toolcall-parse inkling (substring stream 0 i) (< i (length stream))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse inkling stream nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "Inkling all-prefix deltas sum to final"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning))
                 (equal arguments (json-serialize (plist-get call :arguments)))))))
    (let* ((tools (list (list :function (list :name "special_function" :parameters
                                               (list :type "object" :properties
                                                     (list :arg1 (list :type "integer")))))))
           (ministral (nl-llm-toolcall-parser "[SYSTEM_PROMPT] [TOOL_CALLS] [ARGS] [THINK]"
                                              (list :tools tools)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-ministral3.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse ministral input nil))
                 (calls (plist-get actual :tool-calls))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal "success" (nth 1 fields))
                         (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length calls))
                         (cl-loop for expected in expected-calls for call in calls
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches)))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Ministral 3 reasoning and calls match b13726 (%d cases)" count)
       (and (eq 'marked-json (nl-llm-toolcall-parser-format ministral))
            (= count 4) (= mismatches 0)
            (member "[TOOL_CALLS]" (nl-llm-toolcall-trigger-words ministral))))
      (let* ((stream "[THINK]I'm thinking[TOOL_CALLS]special_function[ARGS]{\"arg1\":1}")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length stream))
          (let* ((current (nl-llm-toolcall-parse ministral (substring stream 0 i) (< i (length stream))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse ministral stream nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "Ministral 3 all-prefix deltas match final"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning))
                 (equal arguments (json-serialize (plist-get call :arguments)))))))))
    (let* ((tools (list (list :function (list :name "special_function" :parameters
                                               (list :type "object" :properties
                                                     (list :arg1 (list :type "integer"))
                                                     :required '("arg1"))))))
           (k2 (nl-llm-toolcall-parser "<|ifm|im_start|>assistant" (list :tools tools)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-k2-horizon.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse k2 input nil))
                 (calls (plist-get actual :tool-calls))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length calls))
                         (cl-loop for expected in expected-calls for call in calls
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "K2 Horizon XML/JSON and reasoning match b13726 (%d cases)" count)
       (and (eq 'k2-horizon (nl-llm-toolcall-parser-format k2))
            (= count 4) (= mismatches 0)
            (member "<ifm|tool_calls>" (nl-llm-toolcall-trigger-words k2))
            (string-match-p "k2-call ::= " (nl-llm-toolcall-grammar k2))))
      (let* ((parameters
              (mapconcat (lambda (index)
                           (format "<ifm|arg_key>p%04d</ifm|arg_key><ifm|arg_value>%d</ifm|arg_value>"
                                   index index))
                         (number-sequence 0 4999) ""))
             (text (concat "<ifm|tool_calls><ifm|tool_call>special_function\n"
                           parameters "</ifm|tool_call></ifm|tool_calls>"))
             (result (nl-llm-toolcall-parse k2 text nil))
             (arguments (plist-get (car (plist-get result :tool-calls)) :arguments))
             (passed (and (= 10000 (length arguments))
                          (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
                          (equal :p4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
        (unless passed
          (let ((scan (nl-llm-toolcall--scan-k2-horizon k2 text nil)))
            (princ (format "K2 scale diagnostic parsed=%d args=%d direct-scan=%d scan-args=%d\n"
                           (length (plist-get result :tool-calls))
                           (length arguments) (length (car scan))
                           (length (plist-get (car (car scan)) :arguments))))))
        (nl-llm-toolcall-test-check "K2 Horizon scales a 5,000-parameter call"
          passed))
      (let* ((stream "I'm thinking</ifm|think><ifm|tool_calls>\n<ifm|tool_call>special_function\n<ifm|arg_key>arg1</ifm|arg_key>\n<ifm|arg_value>1</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length stream))
          (let* ((current (nl-llm-toolcall-parse k2 (substring stream 0 i) (< i (length stream))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse k2 stream nil))
               (call (car (plist-get final :tool-calls))))
          (unless (and (equal content (plist-get final :content))
                       (equal reasoning (plist-get final :reasoning))
                       (equal arguments (json-serialize (plist-get call :arguments))))
            (princ (format "K2 delta diagnostic content=%S/%S reasoning=%S/%S args=%S/%S calls=%d\n"
                           content (plist-get final :content) reasoning (plist-get final :reasoning)
                           arguments (and call (json-serialize (plist-get call :arguments)))
                           (length (plist-get final :tool-calls)))))
          (nl-llm-toolcall-test-check "K2 Horizon every-prefix deltas match final"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning))
                 (equal arguments (json-serialize (plist-get call :arguments)))))))
    (let* ((tools (list (list :function (list :name "special_function" :parameters
                                             (list :type "object" :properties
                                                   (list :arg1 (list :type "integer")))))))
           (k3 (nl-llm-toolcall-parser "<|open|><|close|><|sep|><|end_of_msg|>"
                                       (list :tools tools :reasoning-format 'auto)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-kimi-k3.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse k3 input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (call (car (plist-get actual :tool-calls))))
            (setq count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (if (> (length fields) 4)
                             (and call (equal (nth 4 fields) (plist-get call :name))
                                  (equal (json-parse-string (nth 5 fields)
                                                            :object-type 'plist :array-type 'list)
                                         (plist-get call :arguments)))
                           (null call)))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Kimi K3 XTML matches b13726 (%d cases)" count)
       (and (eq 'kimi-k3 (nl-llm-toolcall-parser-format k3)) (= count 3) (= mismatches 0)
            (member "<|open|>tools<|sep|>" (nl-llm-toolcall-trigger-words k3))
            (string-match-p "index=" (nl-llm-toolcall-grammar k3))))
      (let* ((parameters
              (mapconcat (lambda (index)
                           (format "<|open|>argument key=\"p%04d\" type=\"number\"<|sep|>%d<|close|>argument<|sep|>"
                                   index index))
                         (number-sequence 0 4999) ""))
             (text (concat "<|open|>tools<|sep|><|open|>call tool=\"special_function\"<|sep|>"
                           parameters "<|close|>call<|sep|><|close|>tools<|sep|>"))
             (result (nl-llm-toolcall-parse k3 text nil))
             (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
        (nl-llm-toolcall-test-check "Kimi K3 scales a 5,000-parameter call"
          (and (= 10000 (length arguments))
               (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
               (equal :p4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
      (let* ((stream (concat "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>Plan"
                             "<|close|>think<|sep|><|open|>response<|sep|>On it."
                             "<|close|>response<|sep|><|open|>tools<|sep|>"
                             "<|open|>call tool=\"special_function\" index=\"1\"<|sep|>"
                             "<|open|>argument key=\"arg1\" type=\"number\"<|sep|>1"
                             "<|close|>argument<|sep|><|close|>call<|sep|>"
                             "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"))
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length stream))
          (let* ((current (nl-llm-toolcall-parse k3 (substring stream 0 i) (< i (length stream))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse k3 stream nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "Kimi K3 every-prefix deltas match final"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning))
                 call (equal arguments (json-serialize (plist-get call :arguments))))))))
    (let* ((tools (list (list :function (list :name "get_time" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string"))
                                                   :required '("city"))))))
           (ling (nl-llm-toolcall-parser "<role>ASSISTANT</role><arg_key>"
                                         (list :tools tools :reasoning-format 'deepseek)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-ling3.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse ling input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length (plist-get actual :tool-calls)))
                         (cl-loop for expected in expected-calls
                                  for call in (plist-get actual :tool-calls)
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Ling 3 tagged calls and reasoning match b13726 (%d cases)" count)
       (and (eq 'ling3 (nl-llm-toolcall-parser-format ling)) (= count 5) (= mismatches 0)
            (member "</think>" (nl-llm-toolcall-trigger-words ling))
            (string-match-p "<arg_key>" (nl-llm-toolcall-grammar ling))))
      (let* ((stream "Think about it.\n</think>Checking.\n<tool_call>get_time\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call><|role_end|>")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length stream))
          (let* ((current (nl-llm-toolcall-parse ling (substring stream 0 i) (< i (length stream))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse ling stream nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "Ling 3 every-prefix deltas match final"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning)) call
                 (equal arguments (json-serialize (plist-get call :arguments)))))))
      (let ((off (nl-llm-toolcall-parser "<role>ASSISTANT</role><arg_key>"
                                         (list :tools tools :reasoning-format 'deepseek
                                               :thinking-enabled nil))))
        (let ((actual (nl-llm-toolcall-parse off "I need to check it.\n<tool_call>get_time\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>" nil)))
          (nl-llm-toolcall-test-check "Ling 3 disabled thinking leaves text in content"
            (and (equal "I need to check it.\n" (plist-get actual :content))
                 (equal "" (plist-get actual :reasoning))
                 (= 1 (length (plist-get actual :tool-calls)))))))))
    (let* ((tools (list (list :function (list :name "get_time" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string")) :required '("city"))))
                       (list :function (list :name "get_weather" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string")) :required '("city"))))
                       (list :function (list :name "special_function" :parameters
                                             (list :type "object" :properties
                                                   (list :arg1 (list :type "integer")) :required '("arg1"))))))
           (deepseek (nl-llm-toolcall-parser "<｜Assistant｜><｜DSML｜function_calls>"
                                             (list :tools tools :reasoning-format 'deepseek
                                                   :parallel-tool-calls t)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-deepseek-dsml.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse deepseek input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length (plist-get actual :tool-calls)))
                         (cl-loop for expected in expected-calls
                                  for call in (plist-get actual :tool-calls)
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "DeepSeek V3.2 DSML outputs match b13726 (%d cases)" count)
       (and (eq 'deepseek-dsml (nl-llm-toolcall-parser-format deepseek))
            (= count 5) (= mismatches 0)
            (member "<｜DSML｜function_calls>" (nl-llm-toolcall-trigger-words deepseek))
            (string-match-p "dsml-invoke" (nl-llm-toolcall-grammar deepseek))))
      (let* ((stream "Let me check the time<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_time\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length stream))
          (let* ((current (nl-llm-toolcall-parse deepseek (substring stream 0 i) (< i (length stream))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse deepseek stream nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "DeepSeek DSML every-prefix deltas match final"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning)) call
                 (equal arguments (json-serialize (plist-get call :arguments))))))))
    (let* ((tools (list (list :function (list :name "get_time" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string")) :required '("city"))))
                       (list :function (list :name "get_weather" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string")) :required '("city"))))
                       (list :function (list :name "special_function" :parameters
                                             (list :type "object" :properties
                                                   (list :arg1 (list :type "integer")) :required '("arg1"))))))
           (deepseek-v4 (nl-llm-toolcall-parser "<｜Assistant｜><｜DSML｜tool_calls>"
                                                (list :tools tools :reasoning-format 'deepseek
                                                      :parallel-tool-calls t)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-deepseek-v4.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse deepseek-v4 input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list))
                    expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length (plist-get actual :tool-calls)))
                         (cl-loop for expected in expected-calls
                                  for call in (plist-get actual :tool-calls)
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "DeepSeek V4 DSML section matches b13726 (%d cases)" count)
       (and (eq 'deepseek-dsml-v4 (nl-llm-toolcall-parser-format deepseek-v4))
            (= count 5) (= mismatches 0)
            (member "<｜DSML｜tool_calls>" (nl-llm-toolcall-trigger-words deepseek-v4))
            (string-match-p "dsml-invoke" (nl-llm-toolcall-grammar deepseek-v4))))
      (let ((off (nl-llm-toolcall-parser "<｜Assistant｜><｜DSML｜tool_calls>"
                                         (list :tools tools :reasoning-format 'deepseek
                                               :thinking-enabled nil))))
        (let ((actual (nl-llm-toolcall-parse off "Hello, world!\nWhat's up?" nil)))
          (nl-llm-toolcall-test-check "DeepSeek V4 disabled thinking preserves bare content"
            (and (equal "Hello, world!\nWhat's up?" (plist-get actual :content))
                 (equal "" (plist-get actual :reasoning)))))))
    (let* ((tools (list (list :function (list :name "get_time" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string")) :required '("city"))))
                       (list :function (list :name "get_weather" :parameters
                                             (list :type "object" :properties
                                                   (list :city (list :type "string")) :required '("city"))))
                       (list :function (list :name "special_function" :parameters
                                             (list :type "object" :properties
                                                   (list :arg1 (list :type "integer")) :required '("arg1"))))))
           (deepseek-v41 (nl-llm-toolcall-parser "<｜Assistant｜><｜DSML｜ calls>"
                                                 (list :tools tools :reasoning-format 'deepseek
                                                       :parallel-tool-calls t)))
           (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-deepseek-v41.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                 (actual (nl-llm-toolcall-parse deepseek-v41 input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 4))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields)
                                             :object-type 'plist :array-type 'list)) expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls) count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length (plist-get actual :tool-calls)))
                         (cl-loop for expected in expected-calls
                                  for call in (plist-get actual :tool-calls)
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "DeepSeek V4.1 spaced DSML matches b13726 (%d cases)" count)
       (and (eq 'deepseek-dsml-v41 (nl-llm-toolcall-parser-format deepseek-v41))
            (= count 5) (= mismatches 0)
            (member "<｜DSML｜ calls>" (nl-llm-toolcall-trigger-words deepseek-v41))
            (string-match-p "dsml-invoke" (nl-llm-toolcall-grammar deepseek-v41)))))
    (let* ((gemma (nl-llm-toolcall-parser "<|channel>thought<|tool_call>" '(:tools ((:name "get_time")))))
           (input "<|channel>thoughtThinking<|tool_call>call:get_time{city:<|\"|>London<|\"|>, n:2}<tool_call|>")
           (result (nl-llm-toolcall-parse gemma input nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Gemma 4 tagged dict call and thought channel"
        (and (eq 'gemma4 (nl-llm-toolcall-parser-format gemma))
             (equal "Thinking" (plist-get result :reasoning))
             (equal "get_time" (plist-get call :name))
             (equal '(:city "London" :n 2) (plist-get call :arguments))
             (equal "" (plist-get result :content))))
      (let* ((tools (cl-loop for index below 150000
                             collect (list :name (format "tool-%06d" index)
                                           :parameters '(:type "object"))))
             (parser (nl-llm-toolcall-parser
                      "<|tool_call>call:"
                      (list :format 'gemma4 :tools tools)))
             (result (nl-llm-toolcall-parse
                      parser "<|tool_call>call:tool-149999{\"x\":1}<tool_call|>" nil)))
        (nl-llm-toolcall-test-check "Gemma 4 name lookup handles 150,000 tools"
          (and (equal "tool-149999"
                      (plist-get (car (plist-get result :tool-calls)) :name))
               (equal '(:x 1)
                      (plist-get (car (plist-get result :tool-calls)) :arguments)))))
      (let* ((properties
              (mapconcat (lambda (index) (format "p%04d:%d" index index))
                         (number-sequence 0 4999) ","))
             (parser (nl-llm-toolcall-parser
                      "<|tool_call>call:" '(:format gemma4 :tools ((:name "many")))))
             (result (nl-llm-toolcall-parse
                      parser (concat "<|tool_call>call:many{" properties "}<tool_call|>") nil))
             (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
        (nl-llm-toolcall-test-check "Gemma 4 scales a 5,000-property object"
          (and (= 10000 (length arguments))
               (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
               (equal :p4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
      (nl-llm-toolcall-test-check "Gemma 4 trigger and call grammar"
        (and (member "<|tool_call>" (nl-llm-toolcall-trigger-words gemma))
             (string-match-p "gemma4-dict" (nl-llm-toolcall-grammar gemma)))))
    (let* ((input "<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>")
           (required (nl-llm-toolcall-parser
                      "<|channel>thought<|tool_call>"
                      '(:tools ((:name "get_time")) :tool-choice required)))
           (none (nl-llm-toolcall-parser
                  "<|channel>thought<|tool_call>"
                  '(:tools ((:name "get_time")) :tool-choice none)))
           (required-result (nl-llm-toolcall-parse required input nil))
           (none-result (nl-llm-toolcall-parse none input nil)))
      (nl-llm-toolcall-test-check "Gemma 4 required choice accepts source test call"
        (and (= 1 (length (plist-get required-result :tool-calls)))
             (equal "get_time" (plist-get (car (plist-get required-result :tool-calls)) :name))))
      (nl-llm-toolcall-test-check "Gemma 4 none choice leaves tool syntax as content"
        (and (equal input (plist-get none-result :content))
             (null (plist-get none-result :tool-calls)))))
    (let* ((shape-schema '(:type "object" :required ("path" "edits")
                           :properties
                           (:path (:type "string")
                            :edits (:type "array" :items
                                    (:type "object" :required ("oldText" "newText")
                                     :properties (:oldText (:type "string")
                                                  :newText (:type "string")))))))
           (gemma (nl-llm-toolcall-parser
                   "<|channel>thought<|tool_call>"
                   (list :tools (list (list :name "get_time")
                                      (list :name "get_weather")
                                      (list :name "empty_args")
                                      (list :name "special_function")
                                      (list :name "amount")
                                      (list :name "toggle")
                                      (list :name "set_nullable")
                                      (list :name "todo_list")
                                      (list :name "set_config")
                                      (list :name "shape" :parameters shape-schema)
                                      (list :name "odd name")
                                      (list :name "slash/name")
                                      (list :name "東京")))))
           (shape-parser (nl-llm-toolcall-parser
                          "<|channel>thought<|tool_call>"
                          (list :tools (list (list :name "shape" :parameters shape-schema))
                                :tool-choice "shape")))
           (shape-grammar (nl-llm-toolcall-grammar shape-parser))
           (punctuation-schema
            '(:type "object" :required ("x-y")
              :properties (:x-y (:type "string"))))
           (punctuation-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "punctuation" :parameters punctuation-schema))
                   :tool-choice "punctuation")))
           (punctuation-grammar (nl-llm-toolcall-grammar punctuation-parser))
           (additional-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             '(:tools ((:name "shape" :parameters
                       (:type "object" :required ("path")
                        :properties (:path (:type "string"))
                        :additionalProperties t)))
               :tool-choice "shape")))
           (additional-grammar (nl-llm-toolcall-grammar additional-parser))
           (anyof-schema
            '(:anyOf ((:type "object" :required ("city")
                       :properties (:city (:type "string")))
                      (:type "object" :required ("time")
                       :properties (:time (:type "string"))))))
           (anyof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "choose" :parameters anyof-schema))
                   :tool-choice "choose")))
           (anyof-grammar (nl-llm-toolcall-grammar anyof-parser))
           (single-anyof-schema
            '(:oneOf ((:type "object" :required ("only")
                       :properties (:only (:type "string"))))))
           (single-anyof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "single" :parameters single-anyof-schema))
                   :tool-choice "single")))
           (single-anyof-grammar (nl-llm-toolcall-grammar single-anyof-parser))
           (mixed-anyof-schema
            '(:anyOf ((:type "object" :required ("city")
                       :properties (:city (:type "string")))
                      (:type "string" :properties (:ignored (:type "integer")))
                      (:type "string" :properties (:also-ignored (:type "boolean"))))))
           (mixed-anyof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "mixed" :parameters mixed-anyof-schema))
                   :tool-choice "mixed")))
           (mixed-anyof-grammar (nl-llm-toolcall-grammar mixed-anyof-parser))
           (nested-anyof-schema
            '(:anyOf ((:allOf ((:type "object" :required ("city")
                                :properties (:city (:type "string")))))
                      (:type "array"))))
           (nested-anyof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "nested" :parameters nested-anyof-schema))
                   :tool-choice "nested")))
           (nested-anyof-grammar (nl-llm-toolcall-grammar nested-anyof-parser))
           (generic-array-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "items" :parameters '(:type "array")))
                   :tool-choice "items")))
           (generic-array-grammar (nl-llm-toolcall-grammar generic-array-parser))
           (legacy-tuple-schema
            '(:type "array" :items
              ((:type "object" :required ("x") :properties (:x (:type "integer")))
               (:type "string"))))
           (legacy-tuple-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "legacy_pair" :parameters legacy-tuple-schema))
                   :tool-choice "legacy_pair")))
           (legacy-tuple-grammar (nl-llm-toolcall-grammar legacy-tuple-parser))
           (items-wins-schema
            '(:type "array" :items (:type "string")
              :prefixItems ((:type "object" :required ("ignored")
                             :properties (:ignored (:type "integer"))))))
           (items-wins-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "items_wins" :parameters items-wins-schema))
                   :tool-choice "items_wins")))
           (items-wins-grammar (nl-llm-toolcall-grammar items-wins-parser))
           (allof-schema
            '(:allOf ((:type "object" :required ("result")
                       :properties (:result (:type "string"))))))
           (allof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "result" :parameters allof-schema))
                   :tool-choice "result")))
           (allof-grammar (nl-llm-toolcall-grammar allof-parser))
           (multi-allof-schema
            '(:allOf ((:type "object" :required ("left")
                      :properties (:left (:type "string")))
                     (:type "object" :required ("right")
                      :properties (:right (:type "integer"))))))
           (multi-allof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "combined" :parameters multi-allof-schema))
                   :tool-choice "combined")))
           (multi-allof-grammar (nl-llm-toolcall-grammar multi-allof-parser))
           (object-allof-schema
            '(:type "object" :required ("base")
              :properties (:base (:type "string"))
              :allOf ((:type "object" :required ("ignored")
                       :properties (:ignored (:type "integer"))))))
           (object-allof-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "object_allof" :parameters object-allof-schema))
                   :tool-choice "object_allof")))
           (object-allof-grammar (nl-llm-toolcall-grammar object-allof-parser))
           (object-union-schema
            '(:oneOf ((:type "object" :required ("alternative")
                       :properties (:alternative (:type "string"))))
              :properties (:fixed (:type "string")) :required ("fixed")))
           (object-union-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "object_union" :parameters object-union-schema))
                   :tool-choice "object_union")))
           (object-union-grammar (nl-llm-toolcall-grammar object-union-parser))
           (type-list-schema
            '(:type ("object" "string") :required ("path")
              :properties (:path (:type "string"))))
           (type-list-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "typed" :parameters type-list-schema))
                   :tool-choice "typed")))
           (type-list-grammar (nl-llm-toolcall-grammar type-list-parser))
           (tuple-schema
            '(:type "array" :prefixItems ((:type "string") (:type "integer"))))
           (tuple-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "pair" :parameters tuple-schema))
                   :tool-choice "pair")))
           (tuple-grammar (nl-llm-toolcall-grammar tuple-parser))
           (optional-schema
            '(:type "object" :required ("must")
              :properties (:must (:type "string") :maybe (:type "integer"))))
           (optional-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "optional" :parameters optional-schema))
                   :tool-choice "optional")))
           (optional-grammar (nl-llm-toolcall-grammar optional-parser))
           (ref-schema
            '(:$ref "#/$defs/Node"
              :$defs (:Node
                      (:type "object" :required ("name")
                       :properties (:name (:type "string")
                                    :next (:$ref "#/$defs/Node"))))))
           (ref-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "recursive" :parameters ref-schema))
                   :tool-choice "recursive")))
           (ref-grammar (nl-llm-toolcall-grammar ref-parser))
           (array-ref-schema
            '(:$ref "#/$defs/pool/0"
              :$defs (:pool
                      ((:type "object" :required ("kind")
                        :properties (:kind (:type "string")))))))
           (array-ref-parser
            (nl-llm-toolcall-parser
             "<|channel>thought<|tool_call>"
             (list :tools (list (list :name "array_ref" :parameters array-ref-schema))
                   :tool-choice "array_ref")))
           (array-ref-grammar (nl-llm-toolcall-grammar array-ref-parser))
           (count 0) (mismatches 0))
      (nl-llm-toolcall-test-check "Gemma required object and array grammar keeps nested fields"
        (and (string-match-p "gemma4-arguments ::= gemma4-required-0" shape-grammar)
             (string-match-p (regexp-quote "edits:") shape-grammar)
             (string-match-p (regexp-quote "newText:") shape-grammar)
             (string-match-p (regexp-quote "oldText:") shape-grammar)))
      (nl-llm-toolcall-test-check "Gemma identifier key uses its bare spelling only"
        (and (string-match-p (regexp-quote "path:") shape-grammar)
             (not (string-match-p (regexp-quote "<|\\\"|>path<|\\\"|>:") shape-grammar))
             (not (string-match-p (regexp-quote "\\\"path\\\":" ) shape-grammar))
             (not (string-match-p (regexp-quote "'path':") shape-grammar))))
      (nl-llm-toolcall-test-check "Gemma punctuation key has the source's four spellings"
        (let ((slashes (make-string 3 ?\\)))
          (and (string-match-p (regexp-quote "x-y:") punctuation-grammar)
               (string-match-p (regexp-quote
                                (concat "<|" slashes "\"|>x-y<|" slashes "\"|>:"))
                               punctuation-grammar)
               (string-match-p (regexp-quote "'x-y':") punctuation-grammar)
               (string-match-p (regexp-quote
                                (concat slashes "\"x-y" slashes "\":"))
                               punctuation-grammar))))
      (nl-llm-toolcall-test-check "Gemma additional properties grammar appends generic fields"
        (and (string-match-p "gemma4-dict-kv\*" additional-grammar)
             (string-match-p (regexp-quote "path:") additional-grammar)))
      (nl-llm-toolcall-test-check "Gemma anyOf grammar emits shaped alternatives"
        (and (string-match-p "gemma4-required-0 ::= (" anyof-grammar)
             (string-match-p (regexp-quote "city:") anyof-grammar)
             (string-match-p (regexp-quote "time:") anyof-grammar)))
      (nl-llm-toolcall-test-check "Gemma one-child oneOf visits its child directly"
        (and (string-match-p "gemma4-arguments ::= gemma4-required-0" single-anyof-grammar)
             (not (string-match-p "gemma4-required-1" single-anyof-grammar))))
      (nl-llm-toolcall-test-check "Gemma anyOf collapses loose alternatives once"
        (string-match-p
         (regexp-quote "gemma4-required-0 ::= ( gemma4-required-1 | gemma4-value )")
         mixed-anyof-grammar))
      (nl-llm-toolcall-test-check "Gemma nested allOf and array alternatives stay shaped"
        (and (string-match-p
              (regexp-quote "gemma4-required-0 ::= ( gemma4-required-1 | gemma4-required-2 )")
              nested-anyof-grammar)
             (string-match-p (regexp-quote "city:") nested-anyof-grammar)))
      (nl-llm-toolcall-test-check "Gemma array without items keeps generic array shape"
        (and (string-match-p "gemma4-required-0 ::=.*gemma4-value.*gemma4-value"
                             generic-array-grammar)
             (not (string-match-p "gemma4-arguments ::= gemma4-value"
                                  generic-array-grammar))))
      (nl-llm-toolcall-test-check "Gemma single-child allOf grammar uses its child shape"
        (and (string-match-p "gemma4-arguments ::= gemma4-required-0" allof-grammar)
             (string-match-p (regexp-quote "result:") allof-grammar)))
      (nl-llm-toolcall-test-check "Gemma multi-child allOf falls back to generic value"
        (and (string-match-p "gemma4-arguments ::= gemma4-value" multi-allof-grammar)
             (not (string-match-p (regexp-quote "left:") multi-allof-grammar))
             (not (string-match-p (regexp-quote "right:") multi-allof-grammar))))
      (nl-llm-toolcall-test-check "Gemma object properties take precedence over allOf"
        (and (string-match-p (regexp-quote "base:") object-allof-grammar)
             (not (string-match-p (regexp-quote "ignored:") object-allof-grammar))))
      (nl-llm-toolcall-test-check "Gemma properties take precedence over oneOf"
        (and (string-match-p (regexp-quote "fixed:") object-union-grammar)
             (not (string-match-p (regexp-quote "alternative:") object-union-grammar))))
      (nl-llm-toolcall-test-check "Gemma type array expands to shaped alternatives"
        (and (string-match-p (regexp-quote
                              "gemma4-required-0 ::= ( gemma4-required-1 | gemma4-value )")
                             type-list-grammar)
             (string-match-p (regexp-quote "path:") type-list-grammar)))
      (nl-llm-toolcall-test-check "Gemma tuple schema requires ordered fixed-length items"
        (and (string-match-p "gemma4-required-0 ::=.*gemma4-value.*gemma4-value"
                             tuple-grammar)
             (not (string-match-p "gemma4-value\\*" tuple-grammar))))
      (nl-llm-toolcall-test-check "Gemma legacy items tuple keeps fixed item count"
        (and (string-match-p (regexp-quote "x:") legacy-tuple-grammar)
             (string-match-p "gemma4-required-0 ::=.*gemma4-required-1.*gemma4-value"
                             legacy-tuple-grammar)
             (not (string-match-p "gemma4-value\\*" legacy-tuple-grammar))))
      (nl-llm-toolcall-test-check "Gemma items takes precedence over prefixItems"
        (and (string-match-p "gemma4-required-0 ::=.*gemma4-value.*gemma4-value"
                             items-wins-grammar)
             (not (string-match-p (regexp-quote "ignored:") items-wins-grammar))))
      (nl-llm-toolcall-test-check "Gemma optional property may be omitted before required property"
        (and (string-match-p (regexp-quote "maybe:") optional-grammar)
             (string-match-p (regexp-quote "must:") optional-grammar)
             (string-match-p (regexp-quote "gemma4-required-0-rest-1") optional-grammar)
             (string-match-p " | " optional-grammar)))
      (nl-llm-toolcall-test-check "Gemma local recursive $ref uses a reusable grammar rule"
        (and (string-match-p (regexp-quote "gemma4-ref-0 ::= gemma4-required-1") ref-grammar)
             (string-match-p (regexp-quote "next:") ref-grammar)))
      (nl-llm-toolcall-test-check "Gemma local $ref resolves an array index"
        (and (string-match-p (regexp-quote "kind:") array-ref-grammar)
             (string-match-p (regexp-quote "gemma4-ref-0 ::= gemma4-required-1")
                             array-ref-grammar)))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-gemma4.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse gemma input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8))
                 (expected-calls nil) (index 5))
            (while (< index (length fields))
              (push (cons (nth index fields)
                          (json-parse-string (nth (1+ index) fields) :object-type 'plist :array-type 'list
                                             :null-object nil :false-object :false)) expected-calls)
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls))
            (setq count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (string-to-number (nth 4 fields)) (length expected-calls))
                         (= (length expected-calls) (length (plist-get actual :tool-calls)))
                         (cl-loop for expected in expected-calls
                                  for call in (plist-get actual :tool-calls)
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Gemma 4 b13726 dictionary and random fixture (%d cases)" count)
       (and (= count 1085) (= mismatches 0)))
      (let* ((source-input "<|channel>thought\nI'm thinking<channel|>Hello, world!\nWhat's up?")
             (expected-content nil) (expected-reasoning nil)
             (continuation
              (nl-llm-toolcall-parser
               "<|channel>thought<|tool_call>"
               '(:reasoning-format auto :continue-final-message :content
                 :continuation-content "Hello, " :continuation-reasoning "I'm thinking"))))
        (with-temp-buffer
          (insert-file-contents "test/fixtures/llama-b13726-gemma4.tsv")
          (goto-char (point-min))
          (while (and (not (eobp)) (null expected-content))
            (let* ((fields (split-string (buffer-substring-no-properties
                                          (line-beginning-position) (line-end-position)) "\t"))
                   (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8)))
              (when (equal input source-input)
                (setq expected-content
                      (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)
                      expected-reasoning
                      (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
              (forward-line 1))))
        (let ((suffix "world!\nWhat's up?")
              (old (list :content "" :reasoning "" :tool-calls nil))
              (content "") (reasoning "") (index 0))
          (while (<= index (length suffix))
            (let* ((current (nl-llm-toolcall-parse continuation (substring suffix 0 index)
                                                   (< index (length suffix))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning))
                    old current
                    index (1+ index))))
          (nl-llm-toolcall-test-check "Gemma continuation prefixes and deltas match b13726 prefill"
            (and expected-content expected-reasoning
                 (equal expected-content content)
                 (equal expected-reasoning reasoning)
                 (equal expected-content (plist-get old :content))
                 (equal expected-reasoning (plist-get old :reasoning))))))
      (let* ((source-input "<|channel>thought\nI'm thinking<channel|>Hello, world!\nWhat's up?")
             (expected-content nil) (expected-reasoning nil)
             (continuation
              (nl-llm-toolcall-parser
               "<|channel>thought<|tool_call>"
               '(:reasoning-format auto :continue-final-message :reasoning
                 :continuation-content "" :continuation-reasoning "I'm"))))
        (with-temp-buffer
          (insert-file-contents "test/fixtures/llama-b13726-gemma4.tsv")
          (goto-char (point-min))
          (while (and (not (eobp)) (null expected-content))
            (let* ((fields (split-string (buffer-substring-no-properties
                                          (line-beginning-position) (line-end-position)) "\t"))
                   (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8)))
              (when (equal input source-input)
                (setq expected-content
                      (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)
                      expected-reasoning
                      (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
              (forward-line 1))))
        (let ((suffix " thinking<channel|>Hello, world!\nWhat's up?")
              (old (list :content "" :reasoning "" :tool-calls nil))
              (content "") (reasoning "") (index 0))
          (while (<= index (length suffix))
            (let* ((current (nl-llm-toolcall-parse continuation (substring suffix 0 index)
                                                   (< index (length suffix))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning))
                    old current
                    index (1+ index))))
          (nl-llm-toolcall-test-check "Gemma reasoning continuation prefixes and deltas match b13726 prefill"
            (and expected-content expected-reasoning
                 (equal expected-content content)
                 (equal expected-reasoning reasoning)
                 (equal expected-content (plist-get old :content))
                 (equal expected-reasoning (plist-get old :reasoning))))))
      (let* ((bad-input
              "<|tool_call>call:shape{edits:[],path:<|\"|>f.c<|\"|>,other:true}<tool_call|>")
             (bad (nl-llm-toolcall-parse gemma bad-input nil)))
        (nl-llm-toolcall-test-check "Gemma 4 parse retains schema-extra property"
          (plist-get bad :tool-calls)))
      (let* ((bad-input
              "<|tool_call>call:shape{edits:[{oldText:<|\"|>a<|\"|>}],path:<|\"|>f.c<|\"|>}<tool_call|>")
             (bad (nl-llm-toolcall-parse gemma bad-input nil)))
        (nl-llm-toolcall-test-check "Gemma 4 parse retains mismatched nested array item"
          (plist-get bad :tool-calls))))
    (let* ((gemma (nl-llm-toolcall-parser "<|channel>thought<|tool_call>" '(:tools ((:name "get_time")))))
           (stream "<|channel>thoughtReason<|tool_call>call:get_time{nested:{x:[1,true,null]}, city:<|\"|>Paris<|\"|>}<tool_call|>")
           (old (list :content "" :reasoning "" :tool-calls nil))
           (content "") (reasoning "") (call-name "") (arguments "") (i 1))
      (while (<= i (length stream))
        (let* ((current (nl-llm-toolcall-parse gemma (substring stream 0 i) (< i (length stream))))
               (delta (nl-llm-toolcall-delta old current))
               (calls (plist-get delta :tool-calls)))
          (setq content (concat content (plist-get delta :content))
                reasoning (concat reasoning (plist-get delta :reasoning)))
          (when calls
            (setq call-name (concat call-name (or (plist-get (car calls) :name) ""))
                  arguments (concat arguments (plist-get (car calls) :arguments))))
          (setq old current i (1+ i))))
      (let* ((final (nl-llm-toolcall-parse gemma stream nil))
             (call (car (plist-get final :tool-calls))))
        (nl-llm-toolcall-test-check "Gemma 4 every-prefix deltas match final parse"
          (and (equal content (plist-get final :content))
               (equal reasoning (plist-get final :reasoning))
               (equal call-name (plist-get call :name))
               (equal (json-parse-string arguments :object-type 'plist :array-type 'list
                                         :null-object nil :false-object :false)
                      (plist-get call :arguments))))))
    (let* ((functionary (nl-llm-toolcall-parser ">>>all >>>${recipient}"
                                                  '(:tools ((:name "special_function")))))
           (grammar (nl-llm-toolcall-grammar functionary))
           (content (nl-llm-toolcall-parse functionary (concat "all" "\n" "Hello") nil))
           (call (nl-llm-toolcall-parse functionary
                                        (concat "special_function" "\n" "{\"arg1\":1}") nil)))
      (nl-llm-toolcall-test-check "Functionary v3.2 content and recipient JSON call"
        (and (eq 'functionary-v3-2 (nl-llm-toolcall-parser-format functionary))
             (equal "Hello" (plist-get content :content))
             (equal "special_function" (plist-get (car (plist-get call :tool-calls)) :name))
             (equal '(:arg1 1) (plist-get (car (plist-get call :tool-calls)) :arguments))))
      (nl-llm-toolcall-test-check "Functionary v3.2 grammar starts after recipient prefix"
        (and (string-match-p (regexp-quote "root ::= ( name ") grammar)
             (string-match-p (regexp-quote "object )+") grammar)
             (string-match-p (regexp-quote "name ::= \"special_function\"") grammar)
             (not (string-match-p ">>>" (car (split-string grammar "\n"))))))
      (nl-llm-toolcall-test-check "Functionary reference trigger strings"
        (equal '(">>>all" ">>>") (nl-llm-toolcall-trigger-words functionary))))
    (let* ((tools (cl-loop for index below 150000
                           collect (list :name (format "tool-%06d" index)
                                         :parameters '(:type "object"))))
           (parser (nl-llm-toolcall-parser
                    ">>>all >>>${recipient}"
                    (list :format 'functionary-v3-2 :tools tools)))
           (result (nl-llm-toolcall-parse parser ">>>tool-149999\n{" t)))
      (nl-llm-toolcall-test-check "Functionary partial lookup handles 150,000 tools"
        (and (equal "" (plist-get result :content))
             (null (plist-get result :tool-calls)))))
    (let* ((template ">>>all >>>${recipient}")
           (required (nl-llm-toolcall-parser
                      template '(:tools ((:name "lookup") (:name "search"))
                                 :tool-choice :required :parallel-tool-calls nil)))
           (selected (nl-llm-toolcall-parser
                      template '(:tools ((:name "lookup") (:name "search"))
                                 :tool-choice "search")))
           (none (nl-llm-toolcall-parser
                  template '(:tools ((:name "lookup")) :tool-choice :none)))
           (required-grammar (nl-llm-toolcall-grammar required))
           (selected-grammar (nl-llm-toolcall-grammar selected)))
      (nl-llm-toolcall-test-check "Functionary required, none, and named grammar choices"
        (and (string-match-p (regexp-quote "root ::= ( name ") required-grammar)
             (string-match-p (regexp-quote "name ::= \"lookup\" | \"search\"") required-grammar)
             (string-match-p (regexp-quote "name ::= \"search\"") selected-grammar)
             (not (string-match-p (regexp-quote "\"lookup\"") selected-grammar))
             (string-empty-p (nl-llm-toolcall-grammar none)))))
    (let ((functionary (nl-llm-toolcall-parser ">>>all >>>${recipient}"
                                                 '(:tools ((:name "special_function")
                                                           (:name "lookup") (:name "search")
                                                           (:name "update") (:name "odd name")
                                                           (:name "東京")))))
          (functionary-nonparallel
           (nl-llm-toolcall-parser ">>>all >>>${recipient}"
                                   '(:tools ((:name "special_function")
                                             (:name "lookup") (:name "search") (:name "update")
                                             (:name "odd name") (:name "東京"))
                                     :parallel-tool-calls nil)))
          (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-functionary-v3-2.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse functionary input nil))
                 (actual-nonparallel (nl-llm-toolcall-parse functionary-nonparallel input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (if (equal "-" (nth 3 fields)) ""
                              (decode-coding-string
                               (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
                 (calls (plist-get actual :tool-calls))
                 (expected-calls
                  (cl-loop for (name arguments) on (nthcdr 4 fields) by #'cddr
                           collect (list name
                                         (json-parse-string arguments :object-type 'plist
                                                            :array-type 'list :null-object nil
                                                            :false-object :false))))
                 (actual-calls
                  (mapcar (lambda (call)
                            (list (plist-get call :name) (plist-get call :arguments))) calls)))
            (let ((nonparallel-calls
                   (mapcar (lambda (call)
                             (list (plist-get call :name) (plist-get call :arguments)))
                           (plist-get actual-nonparallel :tool-calls)))
                  (expected-nonparallel
                   (if (and (not (string-empty-p content)) (> (length expected-calls) 1))
                       nil
                     expected-calls))
                  (nonparallel-fails
                   (and (not (string-empty-p content)) (> (length expected-calls) 1))))
            (setq count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (equal expected-calls actual-calls)
                         (equal expected-nonparallel nonparallel-calls)
                         (or (not nonparallel-fails)
                             (and (string-empty-p (plist-get actual-nonparallel :content))
                                  (string-empty-p (plist-get actual-nonparallel :reasoning))))
                         (or (equal "success" (nth 1 fields))
                             (and (equal "fail" (nth 1 fields))
                                  (null calls) (string-empty-p content)
                                  (string-empty-p reasoning))))
              (setq mismatches (1+ mismatches)))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Functionary v3.2 b13726 random fixture [16 seeds; %d cases]" count)
       (and (= count 1037) (= mismatches 0)))
      (let* ((source-input
              "<|start_header_id|>assistant<|end_header_id|>\n\n>>>all\nHello, world!\nWhat's up?")
             (expected nil)
             (continuation
              (nl-llm-toolcall-parser
               ">>>all >>>${recipient}"
               '(:continue-final-message :content :continuation-content "Hello, "))))
        (with-temp-buffer
          (insert-file-contents "test/fixtures/llama-b13726-functionary-v3-2.tsv")
          (goto-char (point-min))
          (while (and (not (eobp)) (null expected))
            (let* ((fields (split-string (buffer-substring-no-properties
                                          (line-beginning-position) (line-end-position)) "\t"))
                   (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8)))
              (when (equal input source-input)
                (setq expected (decode-coding-string
                                (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)))
              (forward-line 1))))
        (let ((suffix "world!\nWhat's up?")
              (old (list :content "" :reasoning "" :tool-calls nil))
              (content "") (reasoning "") (index 0))
          (while (<= index (length suffix))
            (let* ((current (nl-llm-toolcall-parse continuation (substring suffix 0 index)
                                                   (< index (length suffix))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning))
                    old current
                    index (1+ index))))
          (nl-llm-toolcall-test-check "Functionary content continuation prefixes and deltas match b13726"
            (and expected (equal expected content)
                 (equal expected (plist-get old :content))
                 (string-empty-p reasoning))))))
    (let ((functionary
           (nl-llm-toolcall-parser
            ">>>all >>>${recipient}"
            '(:tools ((:name "special_function") (:name "lookup") (:name "search")))))
          (streams '("special_function\n{\"arg1\":1}"
                     "all\nBefore call >>>lookup\n{\"arg1\":5}search\n{\"arg1\":6}"))
          (ok t))
      (dolist (stream streams)
        (let ((old (list :content "" :reasoning "" :tool-calls nil))
              (content "") (reasoning "")
              (names (make-hash-table :test 'eql))
              (arguments (make-hash-table :test 'eql)) (index 0))
          (while (<= index (length stream))
            (let* ((current (nl-llm-toolcall-parse functionary (substring stream 0 index)
                                                   (< index (length stream))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning)))
              (dolist (call (plist-get delta :tool-calls))
                (let ((call-index (plist-get call :index)))
                  (when (plist-get call :name)
                    (puthash call-index (plist-get call :name) names))
                  (puthash call-index
                           (concat (gethash call-index arguments "")
                                   (plist-get call :arguments))
                           arguments)))
              (setq old current index (1+ index))))
          (let ((final (nl-llm-toolcall-parse functionary stream nil)))
            (unless (and (equal content (plist-get final :content))
                         (equal reasoning (plist-get final :reasoning))
                         (equal (cl-loop for call in (plist-get final :tool-calls)
                                         for call-index from 0
                                         collect (gethash call-index names))
                                (mapcar (lambda (call) (plist-get call :name))
                                        (plist-get final :tool-calls)))
                         (equal (cl-loop for call in (plist-get final :tool-calls)
                                         for call-index from 0
                                         collect (gethash call-index arguments))
                                (mapcar (lambda (call) (json-serialize
                                                        (plist-get call :arguments)))
                                        (plist-get final :tool-calls))))
              (setq ok nil)))))
      (nl-llm-toolcall-test-check
       "Functionary recipient and mixed-content stream deltas match final parse"
       ok))
    (let ((functionary (nl-llm-toolcall-parser
                        ">>>all >>>${recipient}"
                        '(:tools ((:name "special_function")) :parallel-tool-calls nil)))
          (ok nil))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-functionary-nonparallel.tsv")
        (let* ((fields (split-string (buffer-string) "\t"))
               (input (decode-coding-string (nl-llm-toolcall-test-unhex (nth 0 fields)) 'utf-8))
               (actual (nl-llm-toolcall-parse functionary input nil)))
          (setq ok (and (equal "fail" (nth 1 fields))
                        (string-empty-p (plist-get actual :content))
                        (string-empty-p (plist-get actual :reasoning))
                        (null (plist-get actual :tool-calls))))))
      (nl-llm-toolcall-test-check
       "Functionary nonparallel content plus two calls matches b13726 failure"
       ok))
    (let ((harmony-xml
           (nl-llm-toolcall-parser
            "<|constrain|>xml <rfl:parameter name=\"arg1\">"
            '(:tools ((:name "special_function") (:name "lookup")
                     (:name "odd name") (:name "東京")))))
          (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-harmony-xml.tsv")
        (goto-char (point-min))
        (when (looking-at "# seeds=") (forward-line 1))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse harmony-xml input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (if (equal "-" (nth 3 fields)) ""
                              (decode-coding-string
                               (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
                 (expected-calls
                  (cl-loop for (name arguments) on (nthcdr 4 fields) by #'cddr
                           collect (list name
                                         (json-parse-string arguments :object-type 'plist
                                                            :array-type 'list :null-object nil
                                                            :false-object :false))))
                 (actual-calls
                  (mapcar (lambda (call)
                            (list (plist-get call :name) (plist-get call :arguments)))
                          (plist-get actual :tool-calls))))
            (setq count (1+ count))
            (unless (and (equal "success" (nth 1 fields))
                         (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (equal expected-calls actual-calls))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Harmony XML b13726 PEG fixture (%d cases)" count)
       (and (= count 274) (= mismatches 0)))
      (let ((nonparallel
             (nl-llm-toolcall-parser
              "<|constrain|>xml <rfl:parameter name=\"arg1\">"
              '(:tools ((:name "special_function") (:name "lookup"))
                :parallel-tool-calls nil)))
            (matched nil))
        (with-temp-buffer
          (insert-file-contents
           "test/fixtures/llama-b13726-harmony-xml-nonparallel.tsv")
          (let* ((fields (split-string (buffer-string) "\t"))
                 (input (decode-coding-string
                         (nl-llm-toolcall-test-unhex (nth 0 fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse nonparallel input nil))
                 (calls (plist-get actual :tool-calls)))
            (setq matched
                  (and (equal "success" (nth 1 fields))
                       (equal "" (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                       (equal "" (plist-get actual :content))
                       (equal "" (plist-get actual :reasoning))
                       (= 1 (length calls))
                       (equal (nth 4 fields) (plist-get (car calls) :name))
                       (equal (json-parse-string (nth 5 fields) :object-type 'plist
                                                 :array-type 'list :null-object nil
                                                 :false-object :false)
                              (plist-get (car calls) :arguments))))))
        (nl-llm-toolcall-test-check
         "Harmony XML nonparallel stops after first call like b13726" matched))
      (let* ((tools (cl-loop for index below 150000
                             collect (list :name (format "tool-%06d" index)
                                           :parameters '(:type "object"))))
             (parser (nl-llm-toolcall-parser "<|constrain|>xml <rfl:parameter name=\"x\">"
                                              (list :format 'harmony-xml :tools tools)))
             (result (nl-llm-toolcall-parse
                      parser
                      "<|start|>assistant to=tool-149999<|channel|>analysis <|constrain|>xml<|message|><|call|>"
                      nil))
             (call (car (plist-get result :tool-calls))))
        (nl-llm-toolcall-test-check "Harmony XML name lookup handles 150,000 tools"
          (and (equal "tool-149999" (plist-get call :name))
               (null (plist-get call :arguments)))))
      (let* ((tools (cl-loop for index below 150000
                             collect (list :name (format "tool-%06d" index)
                                           :parameters '(:type "object"))))
             (parser (nl-llm-toolcall-parser
                      "<atem:function_calls>"
                      (list :format 'muse :tools tools)))
             (result (nl-llm-toolcall-parse
                      parser
                      "<|start|>assistant to=tool-149999<|message|><atem:function_calls><atem:invoke name=\"tool-149999\"></atem:invoke></atem:function_calls>"
                      nil)))
        (nl-llm-toolcall-test-check "Muse name lookup handles 150,000 tools"
          (let ((found (car (plist-get result :tool-calls))))
            (and (equal "tool-149999" (plist-get found :name))
                 (null (plist-get found :arguments))))))
      (let* ((tools (cl-loop for index below 150000
                             collect (list :name (format "tool-%06d" index)
                                           :parameters '(:type "object"))))
             (direct (nl-llm-toolcall-parser
                      "<|assistant to=" (list :format 'harmony :tools tools)))
             (gpt-oss (nl-llm-toolcall-parser
                       "<|start|>assistant to=functions.<|channel|>"
                       (list :format 'harmony :tools tools)))
             (direct-result
              (nl-llm-toolcall-parse
               direct "<|assistant to=tool-149999|>{\"x\":1}<|call|>" nil))
             (gpt-oss-result
              (nl-llm-toolcall-parse
               gpt-oss
               " to=functions.tool-149999<|channel|>analysis<|message|>{\"x\":1}<|call|>"
               nil)))
        (nl-llm-toolcall-test-check "Harmony recipient lookup handles 150,000 tools"
          (and (equal "tool-149999"
                      (plist-get (car (plist-get direct-result :tool-calls)) :name))
               (equal '(:x 1)
                      (plist-get (car (plist-get direct-result :tool-calls)) :arguments))))
        (nl-llm-toolcall-test-check "GPT-OSS recipient lookup handles 150,000 tools"
          (and (equal "tool-149999"
                      (plist-get (car (plist-get gpt-oss-result :tool-calls)) :name))
               (equal '(:x 1)
                      (plist-get (car (plist-get gpt-oss-result :tool-calls)) :arguments)))))
      (let* ((parser (nl-llm-toolcall-parser
                      "<|assistant to="
                      '(:format harmony :tools ((:name "special function")))))
             (result (nl-llm-toolcall-parse
                      parser "<|assistant to=special function|>{\"x\":1}<|call|>" nil)))
        (nl-llm-toolcall-test-check "Harmony recipient preserves declared spaces"
          (equal "special function"
                 (plist-get (car (plist-get result :tool-calls)) :name))))
      (let* ((parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml"
               '(:format harmony-xml :tools ((:name "many" :parameters (:type "object"))))))
             (parameters
              (mapconcat (lambda (index)
                           (format "<rfl:parameter name=\"p%04d\">\n%d\n</rfl:parameter>"
                                   index index))
                         (number-sequence 0 4999) ""))
             (text (concat "<|start|>assistant to=many<|channel|>analysis "
                           "<|constrain|>xml<|message|>" parameters "<|call|>"))
             (result (nl-llm-toolcall-parse parser text nil))
             (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
        (nl-llm-toolcall-test-check "Harmony XML scales a 5,000-parameter call"
          (and (= 10000 (length arguments))
               (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
               (equal :p4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
      (nl-llm-toolcall-test-check "Harmony XML trigger and call grammar"
        (and (eq 'harmony-xml (nl-llm-toolcall-parser-format harmony-xml))
             (member "<|start|>assistant to=" (nl-llm-toolcall-trigger-words harmony-xml))
             (string-match-p "harmony-xml-tool-call" (nl-llm-toolcall-grammar harmony-xml))))
      (let* ((integer-schema
              '(:type "object" :properties (:count (:type "integer")
                                :enabled (:type "boolean")
                                :optional-null (:type "null")
                                :price (:type "number")
                                :label (:type "string" :pattern "^[A-Z][0-9]$")
                                :color (:enum ("red" "blue"))
                                :mode (:enum (1 :false nil (:x 1) (2)))
                                :choice (:anyOf ((:type "string") (:type "integer")))
                                :choice-one (:oneOf ((:type "number") (:type "null")))
                                :details (:type "object" :properties (:x (:type "integer"))
                                          :required ("x"))
                                :optional-details (:type "object"
                                                    :properties (:x (:type "integer")))
                                :mixed-details (:type "object"
                                                :properties (:x (:type "integer")
                                                              :y (:type "boolean"))
                                                :required ("x"))
                                :two-optional-details (:type "object"
                                                       :properties (:x (:type "integer")
                                                                     :y (:type "boolean")))
                                :numbers (:type "array" :items (:type "integer"))
                                :one-or-two-numbers (:type "array" :items (:type "integer")
                                                     :minItems 1 :maxItems 2)
                                :two-numbers (:type "array" :items (:type "integer")
                                              :minItems 2 :maxItems 2)
                                :maybe-number (:type "array" :items (:type "integer")
                                               :minItems 0 :maxItems 1)
                                :no-numbers (:type "array" :items (:type "integer")
                                             :maxItems 0)
                                :short-text (:type "string" :minLength 2 :maxLength 4)
                                :date (:type "string" :format "date")
                                :time (:type "string" :format "time")
                                :date-time (:type "string" :format "date-time")
                                :uuid (:type "string" :format "uuid")
                                :pattern-format (:type "string" :pattern "^[A-Z]$"
                                                       :format "uuid")
                                :nested-details (:type "object"
                                                 :properties (:child (:type "object"
                                                                            :properties (:flag (:type "integer")
                                                                                         :meta (:type "object"
                                                                                                  :properties (:enabled (:type "boolean"))
                                                                                                  :required ("enabled")))
                                                                            :required ("flag"))
                                                               :count (:type "integer"))
                                                 :required ("child"))
                                :nested-list (:type "array"
                                               :items (:type "object"
                                                        :properties (:flag (:type "boolean")
                                                                     :count (:type "integer"))
                                                        :required ("flag"))
                                               :minItems 1 :maxItems 3)
                                :empty-details (:type "object")
                                :patterned-list (:type "array"
                                                 :items (:type "string" :pattern "^[A-Z]{2}$")
                                                 :minItems 1 :maxItems 2)
                                :bounded-string-list (:type "array"
                                                      :items (:type "string" :minLength 2 :maxLength 4))
                                :date-string-list (:type "array"
                                                   :items (:type "string" :format "date"))
                                :uuid-string-list (:type "array"
                                                   :items (:type "string" :format "uuid"))
                                :enum-list (:type "array" :items (:enum ("red" "blue")))
                                :union-list (:type "array"
                                             :items (:anyOf ((:type "string") (:type "integer"))))
                                :const-list (:type "array" :items (:const "ready"))
                                :additional-integer (:type "object"
                                                     :properties (:name (:type "string"))
                                                     :required ("name")
                                                     :additionalProperties (:type "integer"))
                                :additional-object-list (:type "array" :minItems 1 :maxItems 2
                                                        :items (:type "object"
                                                                :properties (:label (:type "string"))
                                                                :required ("label")
                                                                :additionalProperties (:type "integer")))
                                :additional-enum (:type "object"
                                                   :properties (:name (:type "string"))
                                                   :additionalProperties (:enum ("red" "blue")))
                                :additional-union (:type "object"
                                                    :properties (:name (:type "string"))
                                                    :additionalProperties
                                                    (:anyOf ((:type "string")
                                                             (:type "integer"))))
                                :additional-object (:type "object"
                                                    :properties (:name (:type "string"))
                                                    :additionalProperties
                                                    (:type "object"
                                                     :properties (:count (:type "integer"))
                                                     :required ("count")))
                                :open-empty-object (:type "object"
                                                    :additionalProperties t)
                                :open-empty-integer-object (:type "object"
                                                             :additionalProperties
                                                             (:type "integer"))
                                :patterned-additional (:type "object"
                                                          :properties (:name (:type "string"))
                                                          :additionalProperties
                                                          (:type "string" :pattern "^x{2,3}$"))
                                :dated-additional (:type "object"
                                                      :properties (:name (:type "string"))
                                                      :additionalProperties
                                                      (:type "string" :format "date"))
                                :time-additional (:type "object"
                                                      :properties (:name (:type "string"))
                                                      :additionalProperties
                                                      (:type "string" :format "time"))
                                :date-time-additional (:type "object"
                                                       :properties (:name (:type "string"))
                                                       :additionalProperties
                                                       (:type "string" :format "date-time"))
                                :uuid-additional (:type "object"
                                                     :properties (:name (:type "string"))
                                                     :additionalProperties
                                                     (:type "string" :format "uuid"))
                                :array-additional (:type "object"
                                                     :properties (:name (:type "string"))
                                                     :additionalProperties
                                                     (:type "array" :minItems 1 :maxItems 2
                                                      :items (:type "integer")))
                                :enum-array-additional (:type "object"
                                                           :properties (:name (:type "string"))
                                                           :additionalProperties
                                                           (:type "array"
                                                            :items (:enum ("red" "blue"))))
                                :const-array-additional (:type "object"
                                                            :properties (:name (:type "string"))
                                                            :additionalProperties
                                                            (:type "array"
                                                             :items (:const "ready")))
                                :union-array-additional (:type "object"
                                                            :properties (:name (:type "string"))
                                                            :additionalProperties
                                                            (:type "array"
                                                             :items (:anyOf ((:type "string")
                                                                             (:type "integer")))))
                                :patterned-array-additional (:type "object"
                                                                :properties (:name (:type "string"))
                                                                :additionalProperties
                                                                (:type "array"
                                                                 :items (:type "string"
                                                                          :pattern "^[A-Z]{2}$")))
                                :object-array-additional (:type "object"
                                                             :properties (:name (:type "string"))
                                                             :additionalProperties
                                                             (:type "array"
                                                              :items (:type "object"
                                                               :properties (:count (:type "integer"))
                                                               :required ("count"))))
                                :formatted-array-additional (:type "object"
                                                                 :properties (:name (:type "string"))
                                                                 :additionalProperties
                                                                 (:type "array"
                                                                  :items (:type "string"
                                                                           :format "date")))
                                :generic-array-additional (:type "object"
                                                               :properties (:name (:type "string"))
                                                               :additionalProperties
                                                               (:type "array"))
                                :nested-integer-array (:type "object"
                                                        :properties
                                                        (:details (:type "object"
                                                                  :properties
                                                                  (:counts (:type "array"
                                                                           :minItems 1 :maxItems 2
                                                                           :items (:type "integer"))))))
                                :nested-enum-array (:type "object"
                                                       :properties
                                                       (:details (:type "object"
                                                                 :properties
                                                                 (:colors (:type "array"
                                                                          :items (:enum ("red" "blue")))))))
                                :nested-const-array (:type "object"
                                                        :properties
                                                        (:details (:type "object"
                                                                  :properties
                                                                  (:states (:type "array"
                                                                           :items (:const "ready"))))))
                                :nested-type-array (:type "object"
                                                       :properties
                                                       (:details (:type "object"
                                                                 :properties
                                                                 (:values (:type "array"
                                                                          :items (:type ("string" "integer")))))))
                                :direct-type-array (:type "array"
                                                          :items (:type ["string" "integer"]))
                                :additional-type-array (:type "object"
                                                              :properties (:name (:type "string"))
                                                              :additionalProperties
                                                              (:type "array"
                                                               :items (:type ("string" "integer"))))
                                :nested-object-array (:type "object"
                                                           :properties
                                                           (:details (:type "object"
                                                                     :properties
                                                                     (:nodes (:type "array"
                                                                              :items (:type "object"
                                                                                       :properties (:count (:type "integer"))
                                                                                       :required ("count")))))))
                                :nested-array (:type "object"
                                                    :properties
                                                    (:details (:type "object"
                                                              :properties
                                                              (:matrix (:type "array"
                                                                       :items (:type "array"
                                                                                :minItems 1 :maxItems 2
                                                                                :items (:type "integer")))))))
                                :nested-pattern-array (:type "object"
                                                            :properties
                                                            (:details (:type "object"
                                                                      :properties
                                                                      (:codes (:type "array"
                                                                               :items (:type "string"
                                                                                        :pattern "^[A-Z]{2}$"))))))
                                :nested-format-array (:type "object"
                                                            :properties
                                                            (:details (:type "object"
                                                                      :properties
                                                                      (:dates (:type "array"
                                                                               :items (:type "string"
                                                                                        :format "date"))
                                                                       :uuids (:type "array"
                                                                                :items (:type "string"
                                                                                         :format "uuid"))
                                                                       :tags (:type "array"
                                                                              :items (:type "string"
                                                                                       :minLength 2 :maxLength 4))))))
                                :nested-string-shapes (:type "object"
                                                            :properties
                                                            (:details (:type "object"
                                                                      :properties
                                                                      (:code (:type "string"
                                                                              :pattern "^[A-Z]{2}$")
                                                                       :date (:type "string" :format "date")
                                                                       :tag (:type "string"
                                                                              :minLength 2 :maxLength 4))))))))
             (typed-parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"count\">"
               (list :tools (list (list :type "function"
                                        :function (list :name "special_function"
                                                        :parameters integer-schema))))))
             (grammar (nl-llm-toolcall-grammar typed-parser))
             (expected nil) (pattern-expected nil))
        (with-temp-buffer
          (insert-file-contents
           "test/fixtures/llama-b13726-harmony-xml-integer-grammar.txt")
          (setq expected (split-string (buffer-string) "\n" t)))
        (with-temp-buffer
          (insert-file-contents
           "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
          (setq pattern-expected (split-string (buffer-string) "\n" t)))
        (nl-llm-toolcall-test-check "Harmony XML scalar parameter grammar matches b13726"
          (and (cl-every (lambda (line) (member line (split-string grammar "\n" t))) expected)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-0" "integer" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-1" "boolean" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-2" "null" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-3" "number" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-4" "harmony-xml-parameter-value-4" grammar)
               (cl-every (lambda (line) (member line pattern-expected))
                         (cl-remove-if-not
                          (lambda (line)
                            (string-prefix-p "harmony-xml-parameter-value-4 ::= " line))
                          (split-string grammar "\n" t)))
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-5" "harmony-xml-parameter-value-5" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-6" "harmony-xml-parameter-value-6" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-7" "harmony-xml-parameter-value-7" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-8" "harmony-xml-parameter-value-8" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-9" "harmony-xml-parameter-value-9" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-10" "harmony-xml-parameter-value-10" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-11" "harmony-xml-parameter-value-11" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-12" "harmony-xml-parameter-value-12" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-13" "harmony-xml-parameter-value-13" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-14" "harmony-xml-parameter-value-14" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-15" "harmony-xml-parameter-value-15" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-17" "harmony-xml-parameter-value-17" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-18" "harmony-xml-parameter-value-18" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-19" "harmony-xml-parameter-value-19" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-20" "harmony-xml-parameter-value-20" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-21" "harmony-xml-parameter-value-21" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-22" "uuid" grammar)
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-23" "harmony-xml-parameter-value-23" grammar)
               (cl-every (lambda (line) (member (cadr (split-string line "\t"))
                                                (split-string grammar "\n" t)))
                         (cl-remove-if-not
                          (lambda (line) (string-prefix-p "uuid\t" line)) pattern-expected))
               (cl-every (lambda (line) (member (cadr (split-string line "\t"))
                                                (split-string grammar "\n" t)))
                         (cl-remove-if-not
                          (lambda (line) (string-prefix-p "pattern-format\t" line))
                          pattern-expected))
               (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-16" "harmony-xml-parameter-value-16" grammar)
               (not (nl-llm-toolcall-test-grammar-line-p "harmony-xml-parameter-0" "json-value" grammar))))
      (let* ((nested-array
              '(:type "array" :items
                (:anyOf ((:type "object" :properties (:x (:type "integer"))
                          :required ("x"))
                         (:type "integer")))))
             (rules (mapcar #'string-trim-right
                            (car (nl-llm-toolcall--harmony-xml-nested-array-rules
                                  nested-array "harmony-xml-parameter-value-65"
                                  #'nl-llm-toolcall--json-serialize-value))))
             (expected-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-union-object-array.txt")
                (split-string (buffer-string) "\n" t))))
        (nl-llm-toolcall-test-check "Harmony XML union array object branch matches b13726"
          (equal rules expected-lines)))
      (let* ((array-schema
              '(:type "array" :items
                (:anyOf ((:type "object" :properties (:x (:type "integer"))
                          :required ("x"))
                         (:type "integer")))))
             (parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"values\">"
               (list :tools
                     (list (list :type "function"
                                 :function
                                 (list :name "union_array_function"
                                       :parameters
                                       (list :type "object"
                                             :properties (list :values array-schema))))))))
             (grammar (nl-llm-toolcall-grammar parser))
             (actual-lines
              (cl-remove-if-not
               (lambda (line) (string-prefix-p "harmony-xml-parameter-value-0" line))
               (split-string grammar "\n" t)))
             (expected-lines
              (mapcar (lambda (line)
                        (replace-regexp-in-string "value-66" "value-0" line t t))
                      (with-temp-buffer
                        (insert-file-contents
                         "test/fixtures/llama-b13726-harmony-xml-union-object-parameter.txt")
                        (split-string (buffer-string) "\n" t)))))
        (nl-llm-toolcall-test-check "Harmony XML parameter array object union matches b13726"
          (equal actual-lines expected-lines)))
      (let* ((union-schema
              '(:anyOf ((:type "object" :properties (:x (:type "integer"))
                        :required ("x"))
                       (:type "integer"))))
             (parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"choice\">"
               (list :tools
                     (list (list :type "function"
                                 :function
                                 (list :name "union_function"
                                       :parameters
                                       (list :type "object"
                                             :properties (list :choice union-schema))))))))
             (grammar (nl-llm-toolcall-grammar parser))
             (actual-lines
              (cl-remove-if-not
               (lambda (line) (string-prefix-p "harmony-xml-parameter-value-0" line))
               (split-string grammar "\n" t)))
             (expected-lines
              (mapcar (lambda (line)
                        (replace-regexp-in-string "value-67" "value-0" line t t))
                      (with-temp-buffer
                        (insert-file-contents
                         "test/fixtures/llama-b13726-harmony-xml-union-object-parameter-root.txt")
                        (split-string (buffer-string) "\n" t)))))
        (nl-llm-toolcall-test-check "Harmony XML root object union matches b13726"
          (equal actual-lines expected-lines)))
      (let* ((object-schema
              '(:type "object"
                :properties
                (:choice (:anyOf ((:type "object" :properties (:x (:type "integer"))
                                   :required ("x"))
                                  (:type "integer"))))
                :required ("choice")))
             (parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"config\">"
               (list :tools
                     (list (list :type "function"
                                 :function
                                 (list :name "object_property_union_function"
                                       :parameters
                                       (list :type "object"
                                             :properties (list :config object-schema))))))))
             (grammar (nl-llm-toolcall-grammar parser))
             (actual-lines
              (cl-remove-if-not
               (lambda (line) (string-prefix-p "harmony-xml-parameter-value-0" line))
               (split-string grammar "\n" t)))
             (expected-lines
              (mapcar (lambda (line)
                        (replace-regexp-in-string "value-68" "value-0" line t t))
                      (with-temp-buffer
                        (insert-file-contents
                         "test/fixtures/llama-b13726-harmony-xml-object-property-union.txt")
                        (split-string (buffer-string) "\n" t)))))
        (nl-llm-toolcall-test-check "Harmony XML object property union matches b13726"
          (equal actual-lines expected-lines)))
      (let* ((additional-schema
              '(:type "object" :properties (:name (:type "string"))
                :additionalProperties
                (:anyOf ((:type "object" :properties (:x (:type "integer"))
                          :required ("x"))
                         (:type "integer")))))
             (parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"config\">"
               (list :tools
                     (list (list :type "function"
                                 :function
                                 (list :name "additional_union_function"
                                       :parameters
                                       (list :type "object"
                                             :properties (list :config additional-schema))))))))
             (grammar (nl-llm-toolcall-grammar parser))
             (actual-lines
              (cl-remove-if-not
               (lambda (line) (string-prefix-p "harmony-xml-parameter-value-0" line))
               (split-string grammar "\n" t)))
             (expected-lines
              (mapcar (lambda (line)
                        (replace-regexp-in-string "value-69" "value-0" line t t))
                      (with-temp-buffer
                        (insert-file-contents
                         "test/fixtures/llama-b13726-harmony-xml-additional-object-union.txt")
                        (split-string (buffer-string) "\n" t)))))
        (nl-llm-toolcall-test-check "Harmony XML additionalProperties union matches b13726"
          (equal actual-lines expected-lines)))
      (let* ((repeat-schema '(:type "object" :properties
                              (:serial (:type "string" :pattern "^[A-Z]{2}[0-9]{3}$"))))
             (repeat-parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"serial\">"
               (list :tools (list (list :type "function"
                                        :function (list :name "pattern_function"
                                                        :parameters repeat-schema))))))
             (repeat-grammar (nl-llm-toolcall-grammar repeat-parser))
             (expected-lines (cl-remove-if-not
                              (lambda (line)
                                (string-match-p "^harmony-xml-parameter-value-0" line))
                              pattern-expected))
             (actual-lines (cl-remove-if-not
                            (lambda (line)
                              (string-match-p "^harmony-xml-parameter-value-0" line))
                            (split-string repeat-grammar "\n" t))))
        (nl-llm-toolcall-test-check "Harmony XML bounded class repeats match b13726"
          (equal expected-lines actual-lines))))
      (let* ((pattern-fixture
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (fixture-line
              (car (cl-remove-if-not
                    (lambda (line) (string-prefix-p "star\t" line)) pattern-fixture)))
             (expected-line (and fixture-line (cadr (split-string fixture-line "\t"))))
             (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                      "^[A-Z]*$" "harmony-xml-pattern-star"
                      #'nl-llm-toolcall--gbnf-literal)))
        (nl-llm-toolcall-test-check "Harmony XML direct star quantifier matches b13726"
          (equal expected-line (and actual (substring actual 0 (1- (length actual)))))))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (fixture-line
              (car (cl-remove-if-not
                    (lambda (line) (string-prefix-p "literal\t" line)) fixture-lines)))
             (expected-line (and fixture-line (cadr (split-string fixture-line "\t"))))
             (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                      "^alpha-42$" "harmony-xml-pattern-literal"
                      #'nl-llm-toolcall--gbnf-literal)))
        (nl-llm-toolcall-test-check "Harmony XML literal string pattern matches b13726"
          (equal expected-line (and actual (substring actual 0 (1- (length actual)))))))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (fixture-line
              (car (cl-remove-if-not
                    (lambda (line) (string-prefix-p "escaped\t" line)) fixture-lines)))
             (expected-line (and fixture-line (cadr (split-string fixture-line "\t"))))
             (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                      "^id\\.json$" "harmony-xml-pattern-escaped"
                      #'nl-llm-toolcall--gbnf-literal)))
        (nl-llm-toolcall-test-check "Harmony XML escaped regex literal matches b13726"
          (equal expected-line (and actual (substring actual 0 (1- (length actual)))))))
      (let ((fixture-lines
             (with-temp-buffer
               (insert-file-contents
                "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
               (split-string (buffer-string) "\n" t)))
            (cases '( ("class-escaped-hyphen" "^[A\\-Z]$")
                      ("class-escaped-close" "^[\\]]$")
                      ("class-escaped-hex" "^[\\x41-\\x5A]$"))))
        (nl-llm-toolcall-test-check
         "Harmony XML escaped character classes match b13726"
         (cl-loop for (label pattern) in cases
                  for fixture-line =
                  (car (cl-remove-if-not
                        (lambda (line) (string-prefix-p (concat label "\t") line))
                        fixture-lines))
                  for expected = (and fixture-line (cadr (split-string fixture-line "\t")))
                  for name = (concat "harmony-xml-pattern-" label)
                  for actual =
                  (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                   pattern name #'nl-llm-toolcall--gbnf-literal)
                  always (equal expected (and actual (substring actual 0 (1- (length actual))))))))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (expected-lines
              (sort (mapcar (lambda (line) (cadr (split-string line "\t")))
                            (cl-remove-if-not
                             (lambda (line) (string-prefix-p "dot\t" line)) fixture-lines))
                    #'string<))
             (actual
              (nl-llm-toolcall--harmony-xml-simple-pattern-rule
               "^a.b$" "harmony-xml-pattern-dot" #'nl-llm-toolcall--gbnf-literal))
             (actual-lines (sort (split-string actual "\n" t) #'string<)))
        (nl-llm-toolcall-test-check "Harmony XML dot pattern matches b13726"
          (equal expected-lines actual-lines)))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (fixture-line
              (car (cl-remove-if-not
                    (lambda (line) (string-prefix-p "alternate\t" line)) fixture-lines)))
             (expected-line (and fixture-line (cadr (split-string fixture-line "\t"))))
             (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                      "^(?:ab|cd)$" "harmony-xml-pattern-alternate"
                      #'nl-llm-toolcall--gbnf-literal)))
        (nl-llm-toolcall-test-check "Harmony XML literal alternatives match b13726"
          (equal expected-line (and actual (substring actual 0 (1- (length actual)))))))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (fixture-line
              (car (cl-remove-if-not
                    (lambda (line) (string-prefix-p "class-alternate\t" line))
                    fixture-lines)))
             (expected-line (and fixture-line (cadr (split-string fixture-line "\t"))))
             (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                      "^([A-Z]|[0-9])$" "harmony-xml-pattern-class-alternate"
                      #'nl-llm-toolcall--gbnf-literal)))
        (nl-llm-toolcall-test-check "Harmony XML class alternatives match b13726"
          (equal expected-line (and actual (substring actual 0 (1- (length actual)))))))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (expected-lines
              (sort (mapcar (lambda (line) (cadr (split-string line "\t")))
                            (cl-remove-if-not
                             (lambda (line) (string-prefix-p "group-dot-star\t" line))
                             fixture-lines)) #'string<))
             (actual
              (nl-llm-toolcall--harmony-xml-simple-pattern-rule
               "^(?:ab|cd).*$" "harmony-xml-pattern-group-dot-star"
               #'nl-llm-toolcall--gbnf-literal))
             (actual-lines (sort (split-string (or actual "") "\n" t) #'string<)))
        (nl-llm-toolcall-test-check
         "Harmony XML alternation with wildcard tail matches b13726"
         (equal expected-lines actual-lines)))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (fixture-line
              (car (cl-remove-if-not
                    (lambda (line) (string-prefix-p "nested\t" line)) fixture-lines)))
             (expected-line (and fixture-line (cadr (split-string fixture-line "\t"))))
             (actual
              (nl-llm-toolcall--harmony-xml-simple-pattern-rule
               "^(?:ab|(?:cd|ef))$" "harmony-xml-pattern-nested"
               #'nl-llm-toolcall--gbnf-literal)))
        (nl-llm-toolcall-test-check "Harmony XML nested alternatives match b13726"
          (equal expected-line (and actual (substring actual 0 (1- (length actual)))))))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (expected-lines
              (sort (mapcar (lambda (line) (cadr (split-string line "\t")))
                            (cl-remove-if-not
                             (lambda (line) (string-prefix-p "group-bounded\t" line))
                             fixture-lines)) #'string<))
             (actual
              (nl-llm-toolcall--harmony-xml-simple-pattern-rule
               "^(?:ab|cd){2,3}$" "harmony-xml-pattern-group-bounded"
               #'nl-llm-toolcall--gbnf-literal))
             (actual-lines (sort (split-string (or actual "") "\n" t) #'string<)))
        (nl-llm-toolcall-test-check "Harmony XML bounded group repeats match b13726"
          (equal expected-lines actual-lines)))
      (let* ((fixture-lines
              (with-temp-buffer
                (insert-file-contents
                 "test/fixtures/llama-b13726-harmony-xml-pattern-grammar.txt")
                (split-string (buffer-string) "\n" t)))
             (expected-lines
              (sort (mapcar (lambda (line) (cadr (split-string line "\t")))
                            (cl-remove-if-not
                             (lambda (line) (string-prefix-p "lower-open\t" line))
                             fixture-lines)) #'string<))
             (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                      "^[0-9]{,3}$" "harmony-xml-pattern-lower-open"
                      #'nl-llm-toolcall--gbnf-literal))
             (actual-lines (sort (split-string (or actual "") "\n" t) #'string<)))
        (nl-llm-toolcall-test-check "Harmony XML empty lower repeat bound matches b13726"
          (equal expected-lines actual-lines)))
      (let ((count 0) (mismatches 0) seeds)
        (with-temp-buffer
          (insert-file-contents
           "test/fixtures/llama-b13726-harmony-xml-pattern-random.tsv")
          (goto-char (point-min))
          (while (not (eobp))
            (let* ((fields (split-string (buffer-substring-no-properties
                                          (line-beginning-position) (line-end-position)) "\t"))
                   (seed (nth 1 fields))
                   (index (nth 2 fields))
                   (pattern (nl-llm-toolcall-test-unhex (nth 3 fields)))
                   (expected (nl-llm-toolcall-test-unhex (nth 4 fields)))
                   (name (concat "harmony-xml-pattern-random-" index))
                   (expected-lines (sort (split-string expected "\n" t) #'string<))
                   (actual (nl-llm-toolcall--harmony-xml-simple-pattern-rule
                            pattern name #'nl-llm-toolcall--gbnf-literal))
                   (actual-lines (sort (split-string (or actual "") "\n" t) #'string<)))
              (cl-pushnew seed seeds :test #'equal)
              (setq count (1+ count))
              (unless (equal expected-lines actual-lines)
                (setq mismatches (1+ mismatches))))
            (forward-line 1)))
        (nl-llm-toolcall-test-check
         (format "Harmony XML seeded pattern grammar differential (%d cases; seeds %s)"
                 count (mapconcat #'identity (nreverse seeds) ","))
         (and (= count 773) (= mismatches 0))))
      (let* ((schema '(:type "object" :properties
                       (:count (:type "integer") :label (:type "string"))))
             (typed-parser
              (nl-llm-toolcall-parser
               "<|constrain|>xml <rfl:parameter name=\"count\">"
               (list :tools (list (list :type "function"
                                        :function (list :name "special_function"
                                                        :parameters schema))))))
             (count 0) (mismatches 0))
        (with-temp-buffer
          (insert-file-contents
           "test/fixtures/llama-b13726-harmony-xml-schema-parse.tsv")
          (goto-char (point-min))
          (while (not (eobp))
            (let* ((fields (split-string (buffer-substring-no-properties
                                          (line-beginning-position) (line-end-position)) "\t"))
                   (input (decode-coding-string
                           (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                   (actual (nl-llm-toolcall-parse typed-parser input nil))
                   (expected-content (decode-coding-string
                                      (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                   (expected-calls
                    (cl-loop for (name arguments) on (nthcdr 4 fields) by #'cddr
                             collect (list name
                                           (json-parse-string arguments :object-type 'plist
                                                              :array-type 'list :null-object nil
                                                              :false-object :false))))
                   (actual-calls
                    (mapcar (lambda (call)
                              (list (plist-get call :name) (plist-get call :arguments)))
                            (plist-get actual :tool-calls))))
              (setq count (1+ count))
              (unless (and (equal "success" (nth 1 fields))
                           (equal expected-content (plist-get actual :content))
                           (equal expected-calls actual-calls))
                (setq mismatches (1+ mismatches))))
            (forward-line 1)))
        (nl-llm-toolcall-test-check
         (format "Harmony XML declared parameter handling matches b13726 (%d cases)" count)
         (and (= count 13) (= mismatches 0))))
      (let* ((stream
              " to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"arg1\">\n1\n</rfl:parameter><|call|>")
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (call-name "") (arguments "") (index 0))
        (while (<= index (length stream))
          (let* ((current (nl-llm-toolcall-parse harmony-xml (substring stream 0 index)
                                                 (< index (length stream))))
                 (delta (nl-llm-toolcall-delta old current)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (dolist (call (plist-get delta :tool-calls))
              (when (plist-get call :name)
                (setq call-name (plist-get call :name)))
              (setq arguments (concat arguments (plist-get call :arguments))))
            (setq old current index (1+ index))))
        (let* ((final (nl-llm-toolcall-parse harmony-xml stream nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check "Harmony XML every-prefix deltas match final call"
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning))
                 (equal call-name (plist-get call :name))
                 (equal arguments (json-serialize (plist-get call :arguments))))))))
    (let* ((olala (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                           '(:tools ((:name "lookup") (:name "search"))
                                             :parallel-tool-calls t)))
           (result (nl-llm-toolcall-parse
                    olala
                    "<|im_start|>assistant<|channel_start|>analysis<|content|>consider<|channel_end|><|channel_start|>final<|content|>answer<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\"c1\"><name>lookup</name><arguments>{\"q\":\"x\"}</arguments></call></toolcalls><|channel_end|>"
                    nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "Olala analysis, final text and JSON tool section"
        (and (eq 'olala (nl-llm-toolcall-parser-format olala))
             (equal "consider" (plist-get result :reasoning))
             (equal "answer" (plist-get result :content))
             (equal "c1" (plist-get call :id))
             (equal "lookup" (plist-get call :name))
             (equal '(:q "x") (plist-get call :arguments)))))
    (let* ((olala (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                           '(:tools ((:name "lookup") (:name "search"))
                                             :parallel-tool-calls t)))
           (grammar (nl-llm-toolcall-grammar olala))
           (single (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                           '(:tools ((:name "lookup") (:name "search"))
                                             :parallel-tool-calls nil)))
           (single-grammar (nl-llm-toolcall-grammar single))
           (selected (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                             '(:tools ((:name "lookup") (:name "search"))
                                               :tool-choice "search")))
           (selected-grammar (nl-llm-toolcall-grammar selected))
           (none (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                         '(:tools ((:name "lookup")) :tool-choice :none))))
      (nl-llm-toolcall-test-check "Olala grammar forces a declared tool in the tools channel"
        (and (string-match-p (regexp-quote "<|channel_start|>tools<|content|><toolcalls>") grammar)
             (string-match-p (regexp-quote "olala-call+") grammar)
             (string-match-p (regexp-quote "lookup") grammar)
             (string-match-p (regexp-quote "search") grammar)
             (string-match-p (regexp-quote "olala-call ") single-grammar)
             (not (string-match-p (regexp-quote "olala-call+") single-grammar))
             (string-match-p (regexp-quote "name ::= \"search\"") selected-grammar)
             (not (string-match-p (regexp-quote "\"lookup\"") selected-grammar))
             (string-empty-p (nl-llm-toolcall-grammar none)))))
    (let ((olala (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                          '(:tools ((:name "lookup") (:name "search"))
                                            :parallel-tool-calls t)))
          (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-olala.tsv")
        (goto-char (point-min))
        (when (looking-at "# seeds=") (forward-line 1))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse olala input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (if (equal "-" (nth 3 fields)) ""
                              (decode-coding-string
                               (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
                 (expected-calls nil) (index 4)
                 (calls (plist-get actual :tool-calls)))
            (while (< index (length fields))
              (push (list :id (nth index fields) :name (nth (1+ index) fields)
                          :arguments (json-parse-string (nth (+ index 2) fields)
                                                        :object-type 'plist :array-type 'list
                                                        :null-object nil :false-object :false))
                    expected-calls)
              (setq index (+ index 3)))
            (setq expected-calls (nreverse expected-calls))
            (setq count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length calls))
                         (cl-loop for expected in expected-calls
                                  for call in calls
                                  always (and (equal (plist-get expected :id) (plist-get call :id))
                                              (equal (plist-get expected :name) (plist-get call :name))
                                              (equal (plist-get expected :arguments)
                                                     (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "Olala b13726 fixture (%d cases)" count)
       (and (= count 261) (= mismatches 0))))
    (let* ((source-input
            "<|im_start|>assistant<|channel_start|>analysis<|content|>I'm thinking<|channel_end|><|channel_start|>final<|content|>Hello, world!\nWhat's up?<|channel_end|>")
           (expected-content nil) (expected-reasoning nil))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-olala.tsv")
        (goto-char (point-min))
        (when (looking-at "# seeds=") (forward-line 1))
        (while (and (not (eobp)) (null expected-content))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8)))
            (when (equal input source-input)
              (setq expected-content
                    (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)
                    expected-reasoning
                    (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
            (forward-line 1))))
      (dolist (case '((:content "Hello, " "I'm thinking" "world!\nWhat's up?"
                        "Olala content continuation")
                      (:reasoning "" "I'm"
                       " thinking<|channel_end|><|channel_start|>final<|content|>Hello, world!\nWhat's up?<|channel_end|>"
                       "Olala reasoning continuation")))
        (let* ((mode (nth 0 case)) (prefix-content (nth 1 case))
               (prefix-reasoning (nth 2 case)) (suffix (nth 3 case))
               (label (nth 4 case))
               (continuation
                (nl-llm-toolcall-parser
                 "<|channel_start|>analysis<|content|><toolcalls>"
                 (list :continue-final-message mode
                       :continuation-content prefix-content
                       :continuation-reasoning prefix-reasoning)))
               (old (list :content "" :reasoning "" :tool-calls nil))
               (content "") (reasoning "") (index 0))
          (while (<= index (length suffix))
            (let* ((current (nl-llm-toolcall-parse continuation (substring suffix 0 index)
                                                   (< index (length suffix))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning))
                    old current index (1+ index))))
          (nl-llm-toolcall-test-check (concat label " prefixes and deltas match b13726")
            (and expected-content expected-reasoning
                 (equal expected-content content)
                 (equal expected-reasoning reasoning)
                 (equal expected-content (plist-get old :content))
                 (equal expected-reasoning (plist-get old :reasoning)))))))
    (let* ((olala (nl-llm-toolcall-parser "<|channel_start|>analysis<|content|><toolcalls>"
                                           '(:tools ((:name "lookup") (:name "search"))
                                             :parallel-tool-calls t)))
           (stream (with-temp-buffer
                     (insert-file-contents "test/fixtures/llama-b13726-olala.tsv")
                     (goto-char (point-min)) (forward-line 3)
                     (decode-coding-string
                      (nl-llm-toolcall-test-unhex
                       (car (split-string (buffer-substring-no-properties
                                           (line-beginning-position) (line-end-position)) "\t")))
                      'utf-8)))
           (old (list :content "" :reasoning "" :tool-calls nil))
           (content "") (reasoning "")
           (args (make-hash-table :test 'eql)) (index 1))
      (while (<= index (length stream))
        (let* ((current (nl-llm-toolcall-parse olala (substring stream 0 index)
                                               (< index (length stream))))
               (delta (nl-llm-toolcall-delta old current)))
          (setq content (concat content (plist-get delta :content))
                reasoning (concat reasoning (plist-get delta :reasoning)))
          (dolist (call (plist-get delta :tool-calls))
            (let ((call-index (plist-get call :index)))
              (puthash call-index
                       (concat (gethash call-index args "") (plist-get call :arguments)) args)))
          (setq old current index (1+ index))))
      (let* ((final (nl-llm-toolcall-parse olala stream nil))
             (calls (plist-get final :tool-calls)))
        (nl-llm-toolcall-test-check "Olala every-prefix parallel deltas match b13726 calls"
          (and (equal content (plist-get final :content))
               (equal reasoning (plist-get final :reasoning))
               (= (length calls) 2)
               (cl-loop for call in calls for call-index from 0
                        always (equal (gethash call-index args)
                                      (json-serialize (plist-get call :arguments))))))))
    (let* ((llm-jp (nl-llm-toolcall-parser "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                                            '(:tools ((:name "special_function")
                                                     (:name "search") (:name "odd name")
                                                     (:name "東京")))))
           (text "<|start|> assistant<|channel|> analysis<|message|>Think<|end|><|start|> assistant<|channel|> final<|message|>Hi<|end|>")
           (plain (nl-llm-toolcall-parse llm-jp text nil))
           (tool (nl-llm-toolcall-parse
                  llm-jp "<|start|> assistant to=functions.special_function<|channel|> analysis<|message|>{\"arg1\":1}" nil)))
      (nl-llm-toolcall-test-check "LLM-jp Harmony space-after-token reasoning and calls"
        (and (eq 'llm-jp-harmony (nl-llm-toolcall-parser-format llm-jp))
             (equal "Think" (plist-get plain :reasoning))
             (equal "Hi" (plist-get plain :content))
             (equal "special_function" (plist-get (car (plist-get tool :tool-calls)) :name))
             (equal '(:arg1 1) (plist-get (car (plist-get tool :tool-calls)) :arguments)))))
    (let* ((schema '(:type "object" :properties (:arg1 (:type "integer"))
                     :required ("arg1")))
           (tool-names '("special_function" "search" "odd name" "東京"))
           (tools (mapcar (lambda (name) (list :name name :parameters schema)) tool-names))
           (llm-jp (nl-llm-toolcall-parser "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                                           (list :tools tools :parallel-tool-calls t)))
          (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-llm-jp-harmony.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse llm-jp input (equal "partial" (nth 1 fields))))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8))
                 (reasoning (if (equal "-" (nth 3 fields)) ""
                              (decode-coding-string
                               (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
                 (expected-calls nil) (index 4)
                 (calls (plist-get actual :tool-calls)))
            (while (< index (length fields))
              (let ((raw-arguments (nth (1+ index) fields)))
                (push (cons (nth index fields)
                            (condition-case nil
                                (json-parse-string raw-arguments
                                                   :object-type 'plist :array-type 'list
                                                   :null-object nil :false-object :false)
                              (error raw-arguments)))
                      expected-calls))
              (setq index (+ index 2)))
            (setq expected-calls (nreverse expected-calls))
            (setq count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal reasoning (plist-get actual :reasoning))
                         (= (length expected-calls) (length calls))
                         (cl-loop for expected in expected-calls for call in calls
                                  always (and (equal (car expected) (plist-get call :name))
                                              (equal (cdr expected) (plist-get call :arguments)))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "LLM-jp Harmony b13726 fixture (%d cases)" count)
       (and (= count 664) (= mismatches 0))))
    (let* ((parser (nl-llm-toolcall-parser
                    "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                    '(:tools ((:name "special_function")))))
           (valid "<|start|> assistant to=functions.special_function<|channel|>analysis<|message|>{\"arg1\":1}")
           (invalid (concat valid "<|end|><|start|> assistant<|channel|>final<|message|>answer"))
           (passed t))
      (dolist (text (list valid invalid))
        (let ((old '(:content "" :reasoning "" :tool-calls nil))
              (arguments "") (index 0))
          (while (<= index (length text))
            (let* ((current (nl-llm-toolcall-parse parser (substring text 0 index)
                                                   (< index (length text))))
                   (delta (nl-llm-toolcall-delta old current)))
              (dolist (call (plist-get delta :tool-calls))
                (setq arguments (concat arguments (or (plist-get call :arguments) ""))))
              (setq old current index (1+ index))))
          (let* ((final (nl-llm-toolcall-parse parser text nil))
                 (call (car (plist-get final :tool-calls))))
            (setq passed
                  (and passed
                       (if (equal text valid)
                           (and call (equal "special_function" (plist-get call :name))
                                (equal (json-serialize (plist-get call :arguments)) arguments))
                         (and (null call) (string-empty-p arguments))))))))
      (nl-llm-toolcall-test-check
       "LLM-jp stream call deltas wait for whole-message validity" passed))
    (let* ((parser (nl-llm-toolcall-parser
                    "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>" nil))
           (text "<|start|> assistant<|channel|> analysis<|message|> unfinished")
           (old '(:content "" :reasoning "" :tool-calls nil))
           (content "") (reasoning "") (index 0))
      (while (<= index (length text))
        (let* ((current (nl-llm-toolcall-parse parser (substring text 0 index)
                                               (< index (length text))))
               (delta (nl-llm-toolcall-delta old current)))
          (setq content (concat content (plist-get delta :content))
                reasoning (concat reasoning (plist-get delta :reasoning))
                old current index (1+ index))))
      (nl-llm-toolcall-test-check
       "LLM-jp incomplete analysis stays empty across every prefix"
       (and (equal "" content) (equal "" reasoning)
            (equal "" (plist-get old :content))
            (equal "" (plist-get old :reasoning))
            (null (plist-get old :tool-calls)))))
    (let* ((source-input
            "<|start|>assistant<|channel|>analysis<|message|>I'm thinking<|end|><|start|>assistant<|channel|>final<|message|>Hello, world!\nWhat's up?")
           (expected-content nil) (expected-reasoning nil))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-llm-jp-harmony.tsv")
        (goto-char (point-min))
        (while (and (not (eobp)) (null expected-content))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8)))
            (when (equal input source-input)
              (setq expected-content
                    (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)
                    expected-reasoning
                    (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
            (forward-line 1))))
      (dolist (case '((:content "Hello, " "I'm thinking" "world!\nWhat's up?"
                        "LLM-jp content continuation")
                      (:reasoning "" "I'm"
                       " thinking<|end|><|start|>assistant<|channel|>final<|message|>Hello, world!\nWhat's up?"
                       "LLM-jp reasoning continuation")))
        (let* ((mode (nth 0 case)) (prefix-content (nth 1 case))
               (prefix-reasoning (nth 2 case)) (suffix (nth 3 case))
               (label (nth 4 case))
               (continuation
                (nl-llm-toolcall-parser
                 "chat_format=llm-jp-harmony-v1 <|start|>assistant<|channel|>analysis<|message|>"
                 (list :continue-final-message mode
                       :continuation-content prefix-content
                       :continuation-reasoning prefix-reasoning)))
               (old (list :content "" :reasoning "" :tool-calls nil))
               (content "") (reasoning "") (index 0))
          (while (<= index (length suffix))
            (let* ((current (nl-llm-toolcall-parse continuation (substring suffix 0 index)
                                                   (< index (length suffix))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning))
                    old current index (1+ index))))
          (nl-llm-toolcall-test-check (concat label " prefixes and deltas match b13726")
            (and expected-content expected-reasoning
                 (equal expected-content content)
                 (equal expected-reasoning reasoning)
                 (equal expected-content (plist-get old :content))
                 (equal expected-reasoning (plist-get old :reasoning)))))))
    (let* ((llm-jp (nl-llm-toolcall-parser
                    "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                    '(:tools ((:name "special_function")))))
           (grammar (nl-llm-toolcall-grammar llm-jp))
           (none (nl-llm-toolcall-parser
                  "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                  '(:tools ((:name "special_function")) :tool-choice :none))))
      (nl-llm-toolcall-test-check "LLM-jp grammar covers spaced role and channel recipient headers"
        (and (string-match-p (regexp-quote "llm-jp-role-call") grammar)
             (string-match-p (regexp-quote "llm-jp-channel-call") grammar)
             (string-match-p (regexp-quote "llm-jp-tool-call") grammar)
             (string-match-p (regexp-quote "<|end|>") grammar)
             (string-match-p (regexp-quote "<|channel|>") grammar)
             (string-match-p (regexp-quote "special_function") grammar)
             (string-empty-p (nl-llm-toolcall-grammar none)))))
    (let* ((template "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>")
           (required (nl-llm-toolcall-parser
                      template '(:tools ((:name "lookup") (:name "search"))
                                 :tool-choice :required :parallel-tool-calls nil)))
           (selected (nl-llm-toolcall-parser
                      template '(:tools ((:name "lookup") (:name "search"))
                                 :tool-choice "search")))
           (required-grammar (nl-llm-toolcall-grammar required))
           (selected-grammar (nl-llm-toolcall-grammar selected)))
      (nl-llm-toolcall-test-check "LLM-jp required choice emits one call and named choice filters tools"
        (and (string-match-p "^root ::= llm-jp-tool-call$" required-grammar)
             (not (string-match-p "<|end|>" required-grammar))
             (string-match-p "^name ::= \\\"search\\\"$" selected-grammar)
             (not (string-match-p "\\\"lookup\\\"" selected-grammar)))))
    (let* ((translate (nl-llm-toolcall-parser "[source_lang_code] [target_lang_code]" nil))
           (result (nl-llm-toolcall-parse translate "<start_of_turn>model\nHello in French" nil)))
      (nl-llm-toolcall-test-check "TranslateGemma strips its model turn prefix"
        (and (eq 'translate-gemma (nl-llm-toolcall-parser-format translate))
             (equal "Hello in French" (plist-get result :content))
             (equal "" (plist-get result :reasoning))
             (null (plist-get result :tool-calls))
             (null (nl-llm-toolcall-trigger-words translate))
             (equal "" (nl-llm-toolcall-grammar translate)))))
    (let ((translate (nl-llm-toolcall-parser "[source_lang_code] [target_lang_code]" nil))
          (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-translate-gemma.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8))
                 (actual (nl-llm-toolcall-parse translate input nil))
                 (content (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)))
            (setq count (1+ count))
            (unless (and (equal content (plist-get actual :content))
                         (equal "" (plist-get actual :reasoning))
                         (null (plist-get actual :tool-calls)))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "TranslateGemma b13726 fixture (%d cases)" count)
       (and (= count 2) (= mismatches 0))))
    (let* ((ns "]<]minimax[>[")
           (minimax (nl-llm-toolcall-parser (concat ns "<tool_call> <invoke name=")
                                             '(:tools ((:name "get_time")))))
           (result (nl-llm-toolcall-parse minimax
                    (concat "<mm:think>Let me check the time</mm:think>" ns "<tool_call>\n"
                            ns "<invoke name=\"get_time\">" ns "<city>Tokyo" ns "</city>"
                            ns "</invoke>" ns "</tool_call>") nil))
           (call (car (plist-get result :tool-calls))))
      (nl-llm-toolcall-test-check "MiniMax M3 namespaced XML arguments and thought"
        (and (eq 'minimax-m3 (nl-llm-toolcall-parser-format minimax))
             (equal "Let me check the time" (plist-get result :reasoning))
             (equal "get_time" (plist-get call :name))
             (equal '(:city "Tokyo") (plist-get call :arguments)))))
    (let* ((ns "]<]minimax[>[")
           (parser (nl-llm-toolcall-parser
                    (concat ns "<tool_call> <invoke name=")
                    '(:tools ((:name "many" :parameters (:type "object"))))))
           (parameters
            (mapconcat (lambda (index)
                         (format "%s<p%04d>%d%s</p%04d>" ns index index ns index))
                       (number-sequence 0 4999) ""))
           (text (concat ns "<tool_call>" ns "<invoke name=\"many\">"
                         parameters ns "</invoke>" ns "</tool_call>"))
           (result (nl-llm-toolcall-parse parser text nil))
           (arguments (plist-get (car (plist-get result :tool-calls)) :arguments)))
      (nl-llm-toolcall-test-check "MiniMax M3 scales a 5,000-parameter call"
        (and (= 10000 (length arguments))
             (equal :p0000 (nth 0 arguments)) (= 0 (nth 1 arguments))
             (equal :p4999 (nth 9998 arguments)) (= 4999 (nth 9999 arguments)))))
    (let* ((ns "]<]minimax[>[")
           (schema '(:type "object" :properties (:config (:type "object"))))
           (parser (nl-llm-toolcall-parser
                    (concat ns "<tool_call> <invoke name=")
                    (list :tools (list (list :name "many" :parameters schema)))))
           (properties
            (mapconcat (lambda (index)
                         (format "%s<p%04d>%d%s</p%04d>" ns index index ns index))
                       (number-sequence 0 4999) ""))
           (text (concat ns "<tool_call>" ns "<invoke name=\"many\">"
                         ns "<config>" properties ns "</config>"
                         ns "</invoke>" ns "</tool_call>"))
           (result (nl-llm-toolcall-parse parser text nil))
           (arguments (plist-get (car (plist-get result :tool-calls)) :arguments))
           (config (plist-get arguments :config)))
      (nl-llm-toolcall-test-check "MiniMax M3 scales a 5,000-property nested object"
        (and (= 10000 (length config))
             (equal :p0000 (nth 0 config)) (= 0 (nth 1 config))
             (equal :p4999 (nth 9998 config)) (= 4999 (nth 9999 config)))))
    (let* ((ns "]<]minimax[>[")
           (schema '(:type "object" :properties
                     (:city (:type "string")
                      :location (:type "object" :properties (:zip (:type "integer"))))))
           (parser (nl-llm-toolcall-parser
                    (concat ns "<tool_call> <invoke name=")
                    (list :tools (list (list :name "get_time" :parameters schema)))))
           (grammar (nl-llm-toolcall-grammar parser)))
      (nl-llm-toolcall-test-check "MiniMax M3 trigger and XML grammar force calls"
        (and (member (concat ns "<tool_call>") (nl-llm-toolcall-trigger-words parser))
             (string-match-p "minimax-invoke ::= " grammar)
             (string-match-p "minimax-param-0 ::= " grammar)
             (string-match-p "minimax-param-2 ::= " grammar)
             (string-match-p "minimax-array ::= " grammar)
             (string-match-p "minimax-text ::= " grammar)
             (string-match-p (regexp-quote (concat ns "</tool_call>")) grammar)))
      (nl-llm-toolcall-test-check "MiniMax M3 none choice emits no forced-call grammar"
        (string-empty-p
         (nl-llm-toolcall-grammar
          (nl-llm-toolcall-parser (concat ns "<tool_call> <invoke name=")
                                  '(:tools ((:name "get_time")) :tool-choice none))))))
    (let* ((ns "]<]minimax[>[")
           (parser (nl-llm-toolcall-parser
                    (concat ns "<tool_call> <invoke name=")
                    '(:tools ((:name "get_time") (:name "get_weather"))
                      :tool-choice required :parallel-tool-calls nil)))
           (grammar (nl-llm-toolcall-grammar parser)))
      (nl-llm-toolcall-test-check "MiniMax required nonparallel grammar forces one invoke"
        (and (string-match-p (regexp-quote "minimax-invoke ws") grammar)
             (not (string-match-p (regexp-quote "minimax-invoke+") grammar)))))
    (let* ((union-schema
            '(:type "object" :properties
              (:label (:oneOf ((:type "string")
                               (:type "object" :properties
                                (:text (:type "string")))))
               :filter (:anyOf ((:type "array" :items (:type "string"))
                                (:type "object" :properties
                                 (:field (:type "string") :op (:type "string"))
                                 :required ("field" "op"))))
               :limit (:oneOf ((:type "integer")
                               (:type "object" :properties
                                (:max (:type "integer")) :required ("max")))))))
           (minimax (nl-llm-toolcall-parser
                     (concat "]<]minimax[>[<tool_call> <invoke name=")
                     (list :tools
                           (append '((:name "get_time" :parameters
                                      (:type "object" :properties (:city (:type "string"))))
                                     (:name "get_weather" :parameters
                                      (:type "object" :properties (:city (:type "string"))))
                                     (:name "special_function" :parameters
                                      (:type "object" :properties
                                       (:arg1 (:type "integer") :name (:type "string"))))
                                     (:name "empty_args" :parameters (:type "object"))
                                     (:name "magic_int" :parameters
                                      (:type "object" :properties (:ref (:type "integer"))))
                                     (:name "amount" :parameters
                                      (:type "object" :properties (:orig (:type "number"))))
                                     (:name "toggle" :parameters
                                      (:type "object" :properties (:enabled (:type "boolean"))))
                                     (:name "imaginary_number" :parameters
                                      (:type "object" :properties
                                       (:number (:type "object" :properties
                                                (:real (:type "number")
                                                 :imaginary (:type "number"))))))
                                     (:name "nested_args" :parameters
                                      (:type "object" :properties
                                       (:tags (:type "array" :items (:type "string"))
                                        :entries (:type "array" :items
                                                 (:type "object" :properties
                                                  (:id (:type "integer")
                                                   :label (:type "string"))))))))
                                   (list (list :name "union_args" :parameters union-schema))))))
          (mismatches 0) (count 0))
      (dolist (fixture '("test/fixtures/llama-b13726-minimax-m3-1.tsv"
                         "test/fixtures/llama-b13726-minimax-m3-2.tsv"))
        (with-temp-buffer
          (insert-file-contents fixture)
          (goto-char (point-min))
          (while (not (eobp))
            (let* ((row (split-string (buffer-substring-no-properties
                                       (line-beginning-position) (line-end-position)) "\t"))
                   (input (nl-llm-toolcall-test-minimax-expand (nth 0 row)))
                   (result (nl-llm-toolcall-parse minimax input nil))
                   (calls (plist-get result :tool-calls))
                   (expected-arguments
                    (if (> (length row) 5)
                        (mapcar (lambda (text)
                                  (json-parse-string text :object-type 'plist :array-type 'list
                                                     :null-object nil :false-object :false))
                                (split-string (nth 5 row) ";" t)))))
              (setq count (1+ count))
              (unless (and (equal "success" (nth 1 row))
                           (equal (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth 2 row)) 'utf-8)
                                  (plist-get result :content))
                           (equal (decode-coding-string
                                   (nl-llm-toolcall-test-unhex (nth 3 row)) 'utf-8)
                                  (plist-get result :reasoning))
                           (equal (if (> (length row) 4) (nth 4 row) "")
                                  (mapconcat (lambda (call) (plist-get call :name)) calls ","))
                           (equal expected-arguments
                                  (mapcar (lambda (call) (plist-get call :arguments)) calls)))
                (setq mismatches (1+ mismatches))))
            (forward-line 1))))
      (nl-llm-toolcall-test-check
       (format "MiniMax M3 b13726 tool fixture (%d cases; seed 2025, 1,000 randomized shapes)" count)
       (and (= count 1022) (= mismatches 0))))
    (let* ((source-input "<mm:think>I'm thinking</mm:think>Hello, world!\nWhat's up?")
           (expected-content nil) (expected-reasoning nil))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-minimax-m3.tsv")
        (goto-char (point-min))
        (while (and (not (eobp)) (null expected-content))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (input (decode-coding-string (nl-llm-toolcall-test-unhex (car fields)) 'utf-8)))
            (when (equal input source-input)
              (setq expected-content
                    (decode-coding-string (nl-llm-toolcall-test-unhex (nth 2 fields)) 'utf-8)
                    expected-reasoning
                    (decode-coding-string (nl-llm-toolcall-test-unhex (nth 3 fields)) 'utf-8)))
            (forward-line 1))))
      (dolist (case '((:content "Hello, " "I'm thinking" "world!\nWhat's up?"
                        "MiniMax M3 content continuation")
                      (:reasoning "" "I'm"
                       " thinking</mm:think>Hello, world!\nWhat's up?"
                       "MiniMax M3 reasoning continuation")))
        (let* ((mode (nth 0 case)) (prefix-content (nth 1 case))
               (prefix-reasoning (nth 2 case)) (suffix (nth 3 case))
               (label (nth 4 case))
               (continuation
                (nl-llm-toolcall-parser
                 "<mm:think> ]<]minimax[>[<invoke name=\"get_time\">"
                 (list :continue-final-message mode
                       :continuation-content prefix-content
                       :continuation-reasoning prefix-reasoning)))
               (old (list :content "" :reasoning "" :tool-calls nil))
               (content "") (reasoning "") (index 0))
          (while (<= index (length suffix))
            (let* ((current (nl-llm-toolcall-parse continuation (substring suffix 0 index)
                                                   (< index (length suffix))))
                   (delta (nl-llm-toolcall-delta old current)))
              (setq content (concat content (plist-get delta :content))
                    reasoning (concat reasoning (plist-get delta :reasoning))
                    old current index (1+ index))))
          (nl-llm-toolcall-test-check (concat label " prefixes and deltas match b13726")
            (and expected-content expected-reasoning
                 (equal expected-content content)
                 (equal expected-reasoning reasoning)
                 (equal expected-content (plist-get old :content))
                 (equal expected-reasoning (plist-get old :reasoning)))))))
    (let ((count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-minimax-schema.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((row (split-string (buffer-substring-no-properties
                                     (line-beginning-position) (line-end-position)) "\t"))
                 (schema (json-parse-string (car row) :object-type 'plist :array-type 'list
                                            :null-object nil :false-object :false)))
            (setq count (1+ count))
            (unless (equal (= 1 (string-to-number (cadr row)))
                           (and schema
                                (nl-llm-toolcall--minimax-may-be-string-p schema schema)))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "MiniMax M3 b13726 may-be-string schema fixture (%d cases)" count)
       (and (= count 12) (= mismatches 0))))
    (let* ((ns "]<]minimax[>[")
           (parser (nl-llm-toolcall-parser
                    (concat ns "<tool_call> <invoke name=")
                    '(:tools ((:name "get_time") (:name "get_weather")))))
           (stream (concat "<mm:think>Calling both</mm:think>"
                           ns "<tool_call>\n"
                           ns "<invoke name=\"get_time\">"
                           ns "<city>Paris" ns "</city>"
                           ns "</invoke>\n"
                           ns "<invoke name=\"get_weather\">"
                           ns "<city>Paris" ns "</city>"
                           ns "</invoke>\n" ns "</tool_call>"))
           (old (list :content "" :reasoning "" :tool-calls nil))
           (content "") (reasoning "") (names "") (arguments "") (i 1))
      (while (<= i (length stream))
        (let* ((current (nl-llm-toolcall-parse parser (substring stream 0 i) (< i (length stream))))
               (delta (nl-llm-toolcall-delta old current)))
          (setq content (concat content (plist-get delta :content))
                reasoning (concat reasoning (plist-get delta :reasoning)))
          (dolist (call (plist-get delta :tool-calls))
            (setq names (concat names (or (plist-get call :name) ""))
                  arguments (concat arguments (plist-get call :arguments))))
          (setq old current i (1+ i))))
      (let* ((final (nl-llm-toolcall-parse parser stream nil))
             (calls (plist-get final :tool-calls)))
        (let ((ok (and (equal content (plist-get final :content))
                       (equal reasoning (plist-get final :reasoning))
                       (equal names (mapconcat (lambda (call) (plist-get call :name)) calls ""))
                       (equal (json-parse-string (concat "[" arguments "]")
                                                 :object-type 'plist :array-type 'list
                                                 :null-object nil :false-object :false)
                              (mapcar (lambda (call)
                                        (json-parse-string
                                         (json-serialize (plist-get call :arguments))
                                         :object-type 'plist :array-type 'list
                                         :null-object nil :false-object :false))
                                      calls)))))
          (nl-llm-toolcall-test-check "MiniMax M3 every-prefix parallel deltas match final parse" ok))))
    (let* ((ns "]<]minimax[>[")
           (parser (nl-llm-toolcall-parser (concat ns "<tool_call> <invoke name=")
                                          '(:tools ((:name "imaginary_number")))))
           (input (concat ns "<tool_call>" ns "<invoke name=\"imaginary_number\">"
                          ns "<number>" ns "<real>1.5" ns "</real>"
                          ns "<imaginary>-2.5" ns "</imaginary>"
                          ns "</number>" ns "</invoke>" ns "</tool_call>"))
           (call (car (plist-get (nl-llm-toolcall-parse parser input nil) :tool-calls))))
      (nl-llm-toolcall-test-check "MiniMax M3 nested object elements"
        (and call (equal "imaginary_number" (plist-get call :name))
             (equal '(:number (:real 1.5 :imaginary -2.5))
                    (plist-get call :arguments)))))
    (let* ((ns "]<]minimax[>[")
           (parser (nl-llm-toolcall-parser (concat ns "<tool_call> <invoke name=")
                                          '(:tools ((:name "nested_args")))))
           (input (concat ns "<tool_call>" ns "<invoke name=\"nested_args\">"
                          ns "<tags>" ns "<item>alpha" ns "</item>"
                          ns "<item>beta" ns "</item>" ns "</tags>"
                          ns "<entries>" ns "<item>" ns "<id>1" ns "</id>"
                          ns "<label>one" ns "</label>" ns "</item>" ns "</entries>"
                          ns "</invoke>" ns "</tool_call>"))
           (call (car (plist-get (nl-llm-toolcall-parse parser input nil) :tool-calls))))
      (nl-llm-toolcall-test-check "MiniMax M3 arrays and nested array objects"
        (and call
             (equal '(:tags ("alpha" "beta") :entries ((:id 1 :label "one")))
                    (plist-get call :arguments)))))
    (let* ((ns "]<]minimax[>[")
           (schema '(:type "object" :properties
                     (:integer (:type "integer")
                      :text (:type "string")
                      :enabled (:type "boolean"))))
           (parser (nl-llm-toolcall-parser
                    (concat ns "<tool_call> <invoke name=")
                    (list :tools (list (list :name "typed" :parameters schema)))))
           (input (concat ns "<tool_call>" ns "<invoke name=\"typed\">"
                          ns "<integer>001" ns "</integer>"
                          ns "<text>123" ns "</text>"
                          ns "<enabled>false" ns "</enabled>"
                          ns "</invoke>" ns "</tool_call>"))
           (call (car (plist-get (nl-llm-toolcall-parse parser input nil) :tool-calls))))
      (nl-llm-toolcall-test-check "MiniMax M3 declared scalar types"
        (and call (equal '(:integer 1 :text "123" :enabled :false)
                         (plist-get call :arguments)))))
    (let* ((command7 (nl-llm-toolcall-parser "Command7" '(:format command7)))
           (result (nl-llm-toolcall-parse
                    command7
                    "<|START_THINKING|>plan<|END_THINKING|><|START_RESPONSE|>answer<|END_RESPONSE|>"
                    nil)))
      (nl-llm-toolcall-test-check "Command7 response markers are stripped"
        (and (equal "plan" (plist-get result :reasoning))
             (equal "answer" (plist-get result :content))
             (member "<|START_RESPONSE|>" (nl-llm-toolcall-trigger-words command7)))))
    (let* ((row (with-temp-buffer
                  (insert-file-contents "test/fixtures/llama-b13726-reasoning.tsv")
                  (split-string (car (split-string (buffer-string) "\n" t)) "\t")))
           (input (replace-regexp-in-string "\\\\n" "\n" (car row) t t))
           (result (nl-llm-toolcall-parse parser input nil)))
      (nl-llm-toolcall-test-check "reference reasoning tag consumes following PEG space"
        (and (equal "success" (nth 1 row))
             (= (string-bytes input) (string-to-number (nth 2 row)))
             (equal (nth 3 row) (plist-get result :reasoning))
             (equal (nth 4 row) (plist-get result :content)))))
    (let ((result (nl-llm-toolcall-parse parser "<think>reason</think>answer" nil)))
      (nl-llm-toolcall-test-check "reasoning extracted" (equal "reason" (plist-get result :reasoning)))
      (nl-llm-toolcall-test-check "content after reasoning" (equal "answer" (plist-get result :content))))
    (let* ((input (mapconcat (lambda (_) "<think>r</think>")
                             (number-sequence 0 4999) ""))
           (result (nl-llm-toolcall--reasoning input)))
      (nl-llm-toolcall-test-check "reasoning scanner scales repeated tags"
        (and (equal "" (car result))
             (equal (make-string 5000 ?r) (cadr result)))))
    (let ((result (nl-llm-toolcall-parse
                   parser "<|START_THINKING|>think<|END_THINKING|><|START_TEXT|>say<|END_TEXT|>" nil)))
      (nl-llm-toolcall-test-check "wrapped thinking marker" (equal "think" (plist-get result :reasoning)))
      (nl-llm-toolcall-test-check "wrapped text marker" (equal "say" (plist-get result :content))))
    (let* ((bad (concat (string-as-unibyte "<think>plan")
                        (unibyte-string 255 254)
                        (string-as-unibyte "</think>caf\303\251 ")
                        (unibyte-string 128)
                        (string-as-unibyte " done")))
           (result (nl-llm-toolcall-parse parser bad nil)))
      (nl-llm-toolcall-test-check "invalid UTF-8 becomes reference replacements"
        (and (equal (concat "plan" (string 65533 65533)) (plist-get result :reasoning))
             (equal (concat "caf" (string 233 32 65533) " done")
                    (plist-get result :content))
             (equal '((:pos 11 :length 1) (:pos 12 :length 1) (:pos 27 :length 1))
                    (plist-get result :invalid-utf8)))))
    (let* ((bad (concat (string-as-unibyte "<think>x</think>a")
                        (unibyte-string 128)
                        (string-as-unibyte "b") (unibyte-string 228 184)))
           (result (nl-llm-toolcall-parse parser bad t)))
      (nl-llm-toolcall-test-check "partial UTF-8 tail is withheld"
        (and (equal "x" (plist-get result :reasoning))
             (equal (concat "a" (string 65533) "b") (plist-get result :content)))))
    (let* ((bad (unibyte-string 97 255 98 33))
           (result (nl-llm-peg-parse
                    (nl-llm-peg-tag "body" (nl-llm-peg-until "!")) bad nil))
           (node (car (plist-get result :nodes))))
      (nl-llm-toolcall-test-check "invalid UTF-8 ranges reach tagged AST nodes"
        (and (equal "a�b" (plist-get node :text))
             (equal '((:pos 1 :length 1)) (plist-get node :invalid-utf8)))))
    (let* ((none-parser (nl-llm-toolcall-parser "<think>" '(:reasoning-format none)))
           (result (nl-llm-toolcall-parse none-parser "<think>literal</think>" nil)))
      (nl-llm-toolcall-test-check "reasoning disabled preserves tags"
        (equal "<think>literal</think>" (plist-get result :content))))
    (let* ((old (list :content "a" :reasoning "r" :tool-calls nil))
           (new (list :content "abc" :reasoning "reason" :tool-calls nil))
           (delta (nl-llm-toolcall-delta old new)))
      (nl-llm-toolcall-test-check "content delta suffix" (equal "bc" (plist-get delta :content)))
      (nl-llm-toolcall-test-check "reasoning delta suffix" (equal "eason" (plist-get delta :reasoning))))
    (let* ((text "hello <tool_call>search {\"q\":\"x\"}</tool_call>!")
           (old (list :content "" :reasoning "" :tool-calls nil))
           (content "") (reasoning "") (arguments "") (index 0))
      (while (< index (length text))
        (let* ((prefix (substring text 0 (1+ index)))
               (current (nl-llm-toolcall-parse parser prefix (< (1+ index) (length text))))
               (delta (nl-llm-toolcall-delta old current))
               (call-deltas (plist-get delta :tool-calls)))
          (setq content (concat content (plist-get delta :content))
                reasoning (concat reasoning (plist-get delta :reasoning)))
          (when call-deltas
            (setq arguments (concat arguments (plist-get (car call-deltas) :arguments))))
          (setq old current index (1+ index))))
      (let* ((final (nl-llm-toolcall-parse parser text nil))
             (call (car (plist-get final :tool-calls))))
        (nl-llm-toolcall-test-check "all-prefix content deltas sum to final"
          (equal content (plist-get final :content)))
        (nl-llm-toolcall-test-check "all-prefix reasoning deltas sum to final"
          (equal reasoning (plist-get final :reasoning)))
        (nl-llm-toolcall-test-check "all-prefix argument deltas sum to final JSON"
          (equal arguments (json-serialize (plist-get call :arguments))))))
    (dolist (case (list (cons python-parser "search(query=\"cats\", page=2)")
                        (cons marked-parser "[TOOL_CALLS]lookup[ARGS]{\"q\":2}")
                        (cons marked-parser
                              "[TOOL_CALLS][{\"name\":\"lookup\",\"arguments\":{\"q\":2},\"id\":\"c1\"}]")
                        (cons json-parser "{\"name\":\"find\",\"arguments\":{\"q\":2}}")
                        (cons harmony-parser "<|assistant to=python|>{\"code\":\"x\"}<|call|>")
                        (cons (nl-llm-toolcall-parser "<|start|>assistant to=functions.<|channel|>" nil)
                              " to=functions.special_function<|channel|>analysis<|message|>{\"arg1\":1}")
                        (cons (nl-llm-toolcall-parser "<|start|>assistant to=functions.<|channel|>" nil)
                              "<|channel|>analysis to=functions.special_function<|message|>{\"arg1\":1}")
                        (cons (nl-llm-toolcall-parser "Command7" '(:format command7))
                              "<|START_ACTION|>[{\"tool_call_id\":\"call_0\",\"tool_name\":\"plan_trip\",\"parameters\":{\"days\":14}}]<|END_ACTION|>")
                        (cons (nl-llm-toolcall-parser "Action:\n```json" nil)
                              "Action:\n```json\n[{\"tool_name\":\"special_function\",\"parameters\":{\"arg1\":1}}]\n```")
                        (cons (nl-llm-toolcall-parser
                               "<atem:function_calls><|eom|>"
                               (list :tools (list (list :function
                                                        (list :name "special_function")))))
                              (concat "<|start|>assistant to=special_function<|message|>"
                                      "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n"
                                      "<atem:parameter name=\"arg1\">1</atem:parameter>\n"
                                      "</atem:invoke>\n</atem:function_calls>"))
                        (cons (nl-llm-toolcall-parser
                               ">>>all >>>${recipient}"
                               '(:tools ((:name "special_function"))))
                              "special_function\n{\"arg1\":1}")
                        (cons (nl-llm-toolcall-parser
                               "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                               '(:tools ((:name "special_function"))))
                              " to=functions.special_function<|channel|>analysis<|message|>{\"arg1\":1}")
                        (cons (nl-llm-toolcall-parser
                               "chat_format=llm-jp-harmony-v1 <|start|> <|channel|>"
                               '(:tools ((:name "special_function") (:name "search"))
                                 :parallel-tool-calls t))
                              (concat "<|start|> assistant to=functions.special_function<|channel|> analysis"
                                      "<|message|>{\"arg1\":1}<|end|><|start|> assistant<|channel|> analysis"
                                      " to=functions.search<|message|>{\"arg1\":2}"))
                        (cons (nl-llm-toolcall-parser "<|tool_call_start|>" nil)
                              (car (split-string
                                    (car (with-temp-buffer
                                           (insert-file-contents "test/fixtures/llama-b13726-lfm2.tsv")
                                           (split-string (buffer-string) "\n" t)))
                                    "\t")))
                        (cons (nl-llm-toolcall-parser "<|tool_call_start|>" nil)
                              (car (split-string
                                    (nth 1 (with-temp-buffer
                                             (insert-file-contents "test/fixtures/llama-b13726-lfm2.tsv")
                                             (split-string (buffer-string) "\n" t)))
                                    "\t")))
                        (cons (nl-llm-toolcall-parser "｜DSML｜function_calls>" nil)
                              (car (split-string
                                    (car (with-temp-buffer
                                           (insert-file-contents "test/fixtures/llama-b13726-dsml.tsv")
                                           (split-string (buffer-string) "\n" t)))
                                    "\t")))
                        (cons (nl-llm-toolcall-parser
                               "<|tool_calls_section_begin|><|tool_call_begin|>" nil)
                              (car (split-string
                                    (nth 1 (with-temp-buffer
                                             (insert-file-contents "test/fixtures/llama-b13726-kimi-k2.tsv")
                                             (split-string (buffer-string) "\n" t)))
                                    "\t")))
                        (cons parser "<think>think</think>reply")))
      (let* ((text (cdr case)) (p (car case))
             (old (list :content "" :reasoning "" :tool-calls nil))
             (content "") (reasoning "") (arguments "") (i 1))
        (while (<= i (length text))
          (let* ((current (nl-llm-toolcall-parse p (substring text 0 i) (< i (length text))))
                 (delta (nl-llm-toolcall-delta old current))
                 (calls (plist-get delta :tool-calls)))
            (setq content (concat content (plist-get delta :content))
                  reasoning (concat reasoning (plist-get delta :reasoning)))
            (when calls (setq arguments (concat arguments (plist-get (car calls) :arguments))))
            (setq old current i (1+ i))))
        (let* ((final (nl-llm-toolcall-parse p text nil))
               (call (car (plist-get final :tool-calls))))
          (nl-llm-toolcall-test-check (concat "all-prefix deltas: " (symbol-name
                                                                      (nl-llm-toolcall-parser-format p)))
            (and (equal content (plist-get final :content))
                 (equal reasoning (plist-get final :reasoning))
                 (if call
                     (equal arguments
                            (if (eq (nl-llm-toolcall-parser-format p) 'kimi-k2)
                                (plist-get call :arguments)
                              (json-serialize (plist-get call :arguments))))
                   (string-empty-p arguments)))))))
    (let ((fixture-dir (expand-file-name "fixtures"
                                         (file-name-directory (or load-file-name buffer-file-name)))))
      (dolist (fixture '("llama-b13726-chat-peg.txt"
                         "llama-b13726-chat-auto-parser.txt"
                         "llama-b13726-chat-template.txt"
                         "llama-b13726-chat.txt"))
        (let ((path (expand-file-name fixture fixture-dir)))
          (when (file-readable-p path)
            (let ((contents
                   (with-temp-buffer
                     (insert-file-contents path)
                     (buffer-string))))
              (nl-llm-toolcall-test-check
               (concat "reference fixture passed: " fixture)
               (nl-llm-toolcall-test-reference-fixture-p fixture contents))))))
      (let* ((start (nl-llm-peg-sequence (nl-llm-peg-token-id 1)
                                         (nl-llm-peg-literal "x")))
             (parser (nl-llm-peg-trigger-rule-start
                      "tool" start (nl-llm-peg-token-id 2)))
             (path (expand-file-name "llama-b13726-token-trigger.gbnf" fixture-dir))
             (expected (with-temp-buffer
                         (insert-file-contents path)
                         (buffer-string)))
             (actual (nl-llm-peg-grammar parser t))
             (rule-lines
              (lambda (text)
                (cl-remove-if-not
                 (lambda (line)
                   (string-match-p "\\`\\(?:root\\|tool-rest\\|trigger\\|trigger-01\\) ::=" line))
                 (split-string text "\n" t)))))
        (nl-llm-toolcall-test-check "PEG token trigger scanner matches b13726 GBNF"
          (equal (funcall rule-lines expected) (funcall rule-lines actual))))
      (let* ((start (nl-llm-peg-token-id 1))
             (parser (nl-llm-peg-trigger-rule-start
                      "tool" start (nl-llm-peg-token-id 2)))
             (path (expand-file-name "llama-b13726-token-only-trigger.gbnf" fixture-dir))
             (expected (with-temp-buffer
                         (insert-file-contents path)
                         (buffer-string)))
             (actual (nl-llm-peg-grammar parser t))
             (rule-lines
              (lambda (text)
                (cl-remove-if-not
                 (lambda (line)
                   (string-match-p "\\`\\(?:root\\|tool-rest\\|trigger\\) ::=" line))
                 (split-string text "\n" t)))))
        (nl-llm-toolcall-test-check "PEG token-only scanner matches b13726 GBNF"
          (equal (funcall rule-lines expected) (funcall rule-lines actual))))
      (let* ((start (nl-llm-peg-sequence (nl-llm-peg-token-id 1)
                                         (nl-llm-peg-literal "xy")))
             (parser (nl-llm-peg-trigger-rule-start
                      "tool" start (nl-llm-peg-token-id 2)))
             (path (expand-file-name "llama-b13726-token-long-trigger.gbnf" fixture-dir))
             (expected (with-temp-buffer
                         (insert-file-contents path)
                         (buffer-string)))
             (actual (nl-llm-peg-grammar parser t))
             (rule-lines
              (lambda (text)
                (cl-remove-if-not
                 (lambda (line)
                   (string-match-p "\\`\\(?:root\\|tool-rest\\|trigger\\|trigger-[0-9]+\\) ::=" line))
                 (split-string text "\n" t)))))
        (nl-llm-toolcall-test-check "PEG long token scanner matches b13726 GBNF"
          (equal (funcall rule-lines expected) (funcall rule-lines actual))))
      (let* ((one-start (nl-llm-peg-sequence (nl-llm-peg-token-id 1)
                                             (nl-llm-peg-literal "x")))
             (two-start (nl-llm-peg-sequence (nl-llm-peg-token-id 2)
                                             (nl-llm-peg-literal "y")))
             (one (nl-llm-peg-trigger-rule-start "one" one-start
                                                (nl-llm-peg-token-id 3)))
             (two (nl-llm-peg-trigger-rule-start "two" two-start
                                                (nl-llm-peg-token-id 4)))
             (parser (nl-llm-peg-choice one two))
             (path (expand-file-name "llama-b13726-multi-token-trigger.gbnf" fixture-dir))
             (expected (with-temp-buffer
                         (insert-file-contents path)
                         (buffer-string)))
             (actual (nl-llm-peg-grammar parser t))
             (rule-lines
              (lambda (text)
                (sort
                 (cl-remove-if-not
                  (lambda (line)
                    (string-match-p "\\`\\(?:root\\|one-rest\\|two-rest\\|trigger\\|trigger-[0-9]+\\) ::=" line))
                  (split-string text "\n" t)) #'string<))))
        (nl-llm-toolcall-test-check "PEG multi-trigger scanner matches b13726 GBNF"
          (equal (funcall rule-lines expected) (funcall rule-lines actual))))
      (let* ((start (nl-llm-peg-sequence (nl-llm-peg-token-id 1)
                                         (nl-llm-peg-token-id 2)))
             (parser (nl-llm-peg-trigger-rule-start
                      "tool" start (nl-llm-peg-token-id 3)))
             (path (expand-file-name "llama-b13726-token-sequence-trigger.gbnf" fixture-dir))
             (expected (with-temp-buffer
                         (insert-file-contents path)
                         (buffer-string)))
             (actual (nl-llm-peg-grammar parser t))
             (rule-lines
              (lambda (text)
                (sort
                 (cl-remove-if-not
                  (lambda (line)
                    (string-match-p "\\`\\(?:root\\|tool-rest\\|trigger\\|trigger-[0-9]+\\) ::=" line))
                  (split-string text "\n" t)) #'string<))))
        (nl-llm-toolcall-test-check "PEG token-sequence scanner matches b13726 GBNF"
          (equal (funcall rule-lines expected) (funcall rule-lines actual))))
      (let* ((first-start (nl-llm-peg-sequence (nl-llm-peg-token-id 1)
                                               (nl-llm-peg-token-id 2)
                                               (nl-llm-peg-token-id 3)))
             (second-start (nl-llm-peg-sequence (nl-llm-peg-token-id 2)
                                                (nl-llm-peg-token-id 5)))
             (first-rule (nl-llm-peg-trigger-rule-start
                          "first" first-start (nl-llm-peg-token-id 4)))
             (second-rule (nl-llm-peg-trigger-rule-start
                           "second" second-start (nl-llm-peg-token-id 3)))
             (parser (nl-llm-peg-choice first-rule second-rule))
             (path (expand-file-name "llama-b13726-token-failure-trigger.gbnf" fixture-dir))
             (expected (with-temp-buffer
                         (insert-file-contents path)
                         (buffer-string)))
             (actual (nl-llm-peg-grammar parser t))
             (rule-lines
              (lambda (text)
                (sort
                 (cl-remove-if-not
                  (lambda (line)
                    (string-match-p "\\`\\(?:root\\|first-rest\\|second-rest\\|trigger\\|trigger-[0-9]+\\) ::=" line))
                  (split-string text "\n" t)) #'string<))))
        (nl-llm-toolcall-test-check "PEG token failure links match b13726 GBNF"
          (equal (funcall rule-lines expected) (funcall rule-lines actual))))
      (let ((path (expand-file-name "llama-b13726-peg-random.tsv" fixture-dir))
            (count 0) (mismatches 0) seed (examples nil))
        (when (file-readable-p path)
          (with-temp-buffer
            (insert-file-contents path)
            (goto-char (point-min))
            (when (looking-at "# seeds=\\([^ ]+\\)")
              (setq seed (match-string 1)))
            (forward-line 1)
            (while (not (eobp))
              (let ((fields (split-string (buffer-substring-no-properties
                                           (line-beginning-position) (line-end-position)) "\t")))
                (when (= (length fields) 11)
                  (let* ((parser (nl-llm-toolcall-test-random-parser
                                  (nth 1 fields) (nth 2 fields) (nth 3 fields)))
                         (partial (equal (nth 5 fields) "1"))
                         (actual (nl-llm-peg-parse parser (nth 4 fields) partial)))
                    (setq count (1+ count))
                    (unless (and (equal (symbol-name (plist-get actual :status))
                                        (nth 6 fields))
                                 (= (plist-get actual :end)
                                    (string-to-number (nth 7 fields)))
                                 (= (length (plist-get actual :nodes))
                                    (string-to-number (nth 8 fields)))
                                 (= (nl-llm-toolcall-test-node-count
                                     (plist-get actual :nodes))
                                    (string-to-number (nth 9 fields)))
                                 (equal (nl-llm-toolcall-test-node-signature
                                         (plist-get actual :nodes))
                                        (if (equal (nth 10 fields) "-") ""
                                          (nth 10 fields))))
                      (setq mismatches (1+ mismatches))
                      (when (< (length examples) 8)
                        (push (format "shape=%s a=%S b=%S input=%S partial=%s expected=%s/%s/n%s/t%s actual=%s/%s/n%s/t%s refnodes=%s localnodes=%s"
                                      (nth 1 fields) (nth 2 fields) (nth 3 fields)
                                      (nth 4 fields) (nth 5 fields) (nth 6 fields)
                                      (nth 7 fields) (nth 8 fields) (nth 9 fields)
                                      (plist-get actual :status) (plist-get actual :end)
                                      (length (plist-get actual :nodes))
                                      (nl-llm-toolcall-test-node-count
                                       (plist-get actual :nodes))
                                      (substring (nth 10 fields) 0
                                                 (min 160 (length (nth 10 fields))))
                                      (substring (nl-llm-toolcall-test-node-signature
                                                  (plist-get actual :nodes)) 0
                                                 (min 160 (length
                                                           (nl-llm-toolcall-test-node-signature
                                                            (plist-get actual :nodes))))))
                              examples))))))
              (forward-line 1))))
        (dolist (example (nreverse examples)) (princ (concat "  " example "\n")))
        (nl-llm-toolcall-test-check
         (format "reference randomized PEG cases seed %s (%d cases)" (or seed "missing") count)
         (and (= count 3008) (= mismatches 0))))
      (let ((path (expand-file-name "llama-b13726-peg-token-not-random.tsv" fixture-dir))
            (count 0) (mismatches 0) seed)
        (when (file-readable-p path)
          (with-temp-buffer
            (insert-file-contents path)
            (goto-char (point-min))
            (when (looking-at "# seeds=\\([^ ]+\\)") (setq seed (match-string 1)))
            (forward-line 1)
            (while (not (eobp))
              (let ((fields (split-string (buffer-substring-no-properties
                                           (line-beginning-position) (line-end-position)) "\t")))
                (when (= (length fields) 6)
                  (let* ((input (decode-coding-string (nl-llm-toolcall-test-unhex
                                                       (nth 1 fields)) 'utf-8))
                         (token-ids (mapcar #'string-to-number
                                            (split-string (nth 2 fields) "," t)))
                         (excluded (mapcar #'string-to-number
                                           (split-string (nth 3 fields) "," t)))
                         (partial (equal (car fields) "1"))
                         (actual (nl-llm-peg-parse (nl-llm-peg-token-not excluded)
                                                   input partial 0 (vconcat token-ids))))
                    (setq count (1+ count))
                    (unless (and (equal (symbol-name (plist-get actual :status))
                                        (nth 4 fields))
                                 (= (plist-get actual :end) (string-to-number (nth 5 fields))))
                      (setq mismatches (1+ mismatches))))))
              (forward-line 1))))
        (nl-llm-toolcall-test-check
         (format "reference token-not differential seeds %s (%d cases)" (or seed "missing") count)
         (and (= count 1600) (= mismatches 0))))
      (let ((path (expand-file-name "llama-b13726-peg-json.tsv" fixture-dir))
            (count 0) (mismatches 0))
        (when (file-readable-p path)
          (with-temp-buffer
            (insert-file-contents path)
            (goto-char (point-min))
            (forward-line 1)
            (while (not (eobp))
              (let ((fields (split-string (buffer-substring-no-properties
                                           (line-beginning-position) (line-end-position)) "\t")))
                (when (= (length fields) 6)
                  (let* ((input (nth 0 fields))
                         (partial (equal (nth 1 fields) "1"))
                         (actual (nl-llm-peg-parse (nl-llm-peg-json) input partial))
                         (nodes (plist-get actual :nodes)))
                    (setq count (1+ count))
                    (unless (and (equal (symbol-name (plist-get actual :status))
                                        (nth 2 fields))
                                 (= (plist-get actual :end)
                                    (string-to-number (nth 3 fields)))
                                 (= (length nodes)
                                    (string-to-number (nth 4 fields)))
                                 (= (nl-llm-toolcall-test-node-count nodes)
                                    (string-to-number (nth 5 fields))))
                      (when (< mismatches 12)
                        (princ (format "JSON mismatch input=%S expected=%S/%s/%s actual=%S/%S/%s\n"
                                       input (nth 2 fields) (nth 3 fields) (nth 5 fields)
                                       (plist-get actual :status) (plist-get actual :end)
                                       (nl-llm-toolcall-test-node-count nodes))))
                      (setq mismatches (1+ mismatches))))))
              (forward-line 1))))
        (nl-llm-toolcall-test-check
         (format "reference partial JSON cases (%d cases)" count)
         (and (= count 17) (= mismatches 0)))))
    (let ((parser (nl-llm-peg-python-value)) (count 0) (mismatches 0))
      (with-temp-buffer
        (insert-file-contents "test/fixtures/llama-b13726-python-peg.tsv")
        (goto-char (point-min))
        (while (not (eobp))
          (let* ((fields (split-string (buffer-substring-no-properties
                                        (line-beginning-position) (line-end-position)) "\t"))
                 (actual (nl-llm-peg-parse parser (nth 0 fields)
                                           (equal (nth 1 fields) "1")))
                 (nodes (plist-get actual :nodes)))
            (setq count (1+ count))
            (unless (and (equal (symbol-name (plist-get actual :status)) (nth 2 fields))
                         (= (plist-get actual :end) (string-to-number (nth 3 fields)))
                         (or (equal (nth 2 fields) "fail")
                             (and (= (length nodes) (string-to-number (nth 4 fields)))
                                  (= (nl-llm-toolcall-test-node-count nodes)
                                     (string-to-number (nth 5 fields))))))
              (when (< mismatches 12)
                (princ (format "Python mismatch %S expected %S/%s/%s got %S/%s/%s\n"
                               (nth 0 fields) (nth 2 fields) (nth 3 fields) (nth 5 fields)
                               (plist-get actual :status) (plist-get actual :end)
                               (nl-llm-toolcall-test-node-count nodes))))
              (setq mismatches (1+ mismatches))))
          (forward-line 1)))
      (nl-llm-toolcall-test-check
       (format "reference recursive Python PEG cases (%d cases)" count)
       (and (= count 528) (= mismatches 0))))
    (let ((path (expand-file-name "fixtures/llama-b13726-peg-json-random.tsv"
                                  (file-name-directory (or load-file-name buffer-file-name))))
          (parser (nl-llm-peg-json)) (count 0) (mismatches 0) seeds)
      (when (file-readable-p path)
        (with-temp-buffer
          (insert-file-contents path)
          (goto-char (point-min))
          (when (looking-at "# seeds=\\([^ ]+\\)") (setq seeds (match-string 1)))
          (forward-line 1)
          (while (not (eobp))
            (let ((fields (split-string (buffer-substring-no-properties
                                         (line-beginning-position) (line-end-position)) "\t")))
              (when (= (length fields) 6)
                (let* ((input (nl-llm-toolcall-test-unhex (nth 0 fields)))
                       (partial (equal (nth 1 fields) "1"))
                       (actual (nl-llm-peg-parse parser input partial))
                       (nodes (plist-get actual :nodes)))
                  (setq count (1+ count))
                  (unless (and (equal (symbol-name (plist-get actual :status))
                                      (nth 2 fields))
                               (= (plist-get actual :end) (string-to-number (nth 3 fields)))
                               (= (length nodes) (string-to-number (nth 4 fields)))
                               (= (nl-llm-toolcall-test-node-count nodes)
                                  (string-to-number (nth 5 fields))))
                    (when (< mismatches 12)
                      (princ (format "Random JSON mismatch input=%S expected=%S/%s/%s actual=%S/%S/%s\n"
                                     input (nth 2 fields) (nth 3 fields) (nth 5 fields)
                                     (plist-get actual :status) (plist-get actual :end)
                                     (nl-llm-toolcall-test-node-count nodes))))
                    (setq mismatches (1+ mismatches))))))
            (forward-line 1))))
      (nl-llm-toolcall-test-check
       (format "random JSON differential seeds %s (%d cases)" (or seeds "missing") count)
       (and (= count 1024) (= mismatches 0))))
    (princ (format "NL-LLM-TOOLCALL %s (%d checks; %d failures)\n"
                   (if (= nl-llm-toolcall-test-failures 0) "ALL-PASS" "FAIL")
                   nl-llm-toolcall-test-count nl-llm-toolcall-test-failures))
    (kill-emacs (if (= nl-llm-toolcall-test-failures 0) 0 1))))

)
(nl-llm-toolcall-test-run)
;;; toolcall-test.el ends here

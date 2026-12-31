;;; nl-llm-peg.el --- Small incremental PEG parser combinators -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
;; This file implements the character-input subset used by chat parsers.

;;; Code:

(require 'cl-lib)
(require 'json)

(cl-defstruct (nl-llm-peg-parser (:constructor nl-llm-peg--parser (kind args)))
  kind args trigger token-text)

(defvar nl-llm-peg--token-ids nil
  "Dynamically bound per-character token IDs for one PEG parse.")

(defvar nl-llm-peg-token-id-map nil
  "Host vocabulary mapping token text to token IDs.
This may be an alist or hash table and is consulted by `nl-llm-peg-token'.")

(defvar nl-llm-peg--invalid-utf8-ranges nil
  "Invalid UTF-8 byte ranges for the active normalized parse.")

(defvar nl-llm-peg--grammar-definitions nil)
(defvar nl-llm-peg--grammar-seen nil)
(defvar nl-llm-peg--grammar-triggers nil)
(defvar nl-llm-peg--grammar-ref-active nil)

(defun nl-llm-peg--normalize-utf8 (text partial)
  "Return decoded TEXT and invalid byte runs, withholding a partial tail.
The return value is (DECODED INVALID-RUNS), where each invalid run is a
(:pos BYTE-OFFSET :length BYTE-LENGTH) plist."
  (if (multibyte-string-p text) (list text nil)
    (let ((limit (length text)) (i 0) (char-pos 0) pieces invalid
          run-start run-length run-char-pos)
      (cl-labels ((flush-run ()
                    (when run-start
                      (push (list :pos run-start :length run-length
                                  :char-pos run-char-pos) invalid)
                      (setq run-start nil run-length 0 run-char-pos nil))))
        (while (< i limit)
          (let* ((b0 (aref text i)) (need (cond ((< b0 128) 1)
                                                ((and (>= b0 194) (<= b0 223)) 2)
                                                ((and (>= b0 224) (<= b0 239)) 3)
                                                ((and (>= b0 240) (<= b0 244)) 4)
                                                (t 0))))
            (if (= need 1)
                (progn (flush-run) (push (char-to-string b0) pieces)
                       (setq i (1+ i) char-pos (1+ char-pos)))
              (let ((complete (and (> need 0) (<= (+ i need) limit)))
                    (valid (> need 0)) (cp 0))
                (when (and (> need 1) complete)
                  (dotimes (offset (1- need))
                    (let ((byte (aref text (+ i offset 1))))
                      (unless (and (>= byte 128) (<= byte 191)) (setq valid nil))))
                  (let ((b1 (aref text (1+ i))))
                    (when (or (and (= b0 224) (< b1 160))
                              (and (= b0 237) (> b1 159))
                              (and (= b0 240) (< b1 144))
                              (and (= b0 244) (> b1 143)))
                      (setq valid nil)))
                  (when valid
                    (setq cp (logand b0 (if (= need 2) 31 (if (= need 3) 15 7))))
                    (dotimes (offset (1- need))
                      (setq cp (+ (ash cp 6) (logand (aref text (+ i offset 1)) 63))))))
                (cond
                 ((and (> need 1) (not complete) partial)
                  (setq i limit))
                 (valid (flush-run) (push (char-to-string cp) pieces)
                        (setq i (+ i need) char-pos (1+ char-pos)))
                 (t (unless run-start
                      (setq run-start i run-length 0 run-char-pos char-pos))
                    (push (char-to-string 65533) pieces)
                    (setq run-length (1+ run-length) i (1+ i)
                          char-pos (1+ char-pos)))))))
        (flush-run))
      (list (apply #'concat (nreverse pieces)) (nreverse invalid))))))

(defun nl-llm-peg-eps () "Match the empty string." (nl-llm-peg--parser 'eps nil))
(defun nl-llm-peg-literal (string) "Match STRING literally." (nl-llm-peg--parser 'literal string))
(defun nl-llm-peg-any () "Match one character." (nl-llm-peg--parser 'any nil))
(defun nl-llm-peg-start () "Match the start of the input." (nl-llm-peg--parser 'start nil))
(defun nl-llm-peg-end () "Match the end of the input." (nl-llm-peg--parser 'end nil))
(defun nl-llm-peg-token (string)
  "Match STRING as a registered special token, or as a literal otherwise."
  (let ((id (if (hash-table-p nl-llm-peg-token-id-map)
                (gethash string nl-llm-peg-token-id-map)
              (cdr (assoc-string string nl-llm-peg-token-id-map t)))))
    (if (integerp id)
        (let ((parser (nl-llm-peg-token-id id)))
          (setf (nl-llm-peg-parser-token-text parser) string)
          parser)
      (nl-llm-peg-literal string))))
(defun nl-llm-peg-token-id (id)
  "Match token ID ID at the current offset using `nl-llm-peg-parse' input."
  (nl-llm-peg--parser 'token-id id))
(defun nl-llm-peg-token-not (ids)
  "Match one token whose ID is not in IDS.
TOKEN IDs come from the per-character mapping passed to `nl-llm-peg-parse'."
  (nl-llm-peg--parser 'token-not (copy-sequence ids)))
(defun nl-llm-peg-token-set (strings &optional negate)
  "Match one of STRINGS, or any other character when NEGATE is non-nil."
  (nl-llm-peg--parser 'token-set (list strings negate)))
(defun nl-llm-peg-rule-ref (name)
  "Create a recursive parser reference named NAME.
Define it with `nl-llm-peg-define-rule'."
  (nl-llm-peg--parser 'rule-ref
                      (cons (nl-llm-peg--grammar-rule-name name) nil)))
(defun nl-llm-peg-define-rule (reference parser)
  "Set REFERENCE's parser body to PARSER and return REFERENCE."
  (unless (and (nl-llm-peg-parser-p reference)
               (eq (nl-llm-peg-parser-kind reference) 'rule-ref)
               (nl-llm-peg-parser-p parser))
    (signal 'wrong-type-argument (list 'nl-llm-peg-parser reference parser)))
  (setcdr (nl-llm-peg-parser-args reference) parser)
  reference)
(defun nl-llm-peg-trigger-rule (name parser)
  "Define a named trigger rule NAME around PARSER."
  (let ((reference (nl-llm-peg-rule-ref name)))
    (nl-llm-peg-define-rule reference parser)
    (setf (nl-llm-peg-parser-trigger reference) t)
    reference))
(defun nl-llm-peg-trigger-rule-start (name start rest)
  "Define trigger rule NAME from non-empty START followed by REST."
  (unless (and (nl-llm-peg-parser-p start) (nl-llm-peg-parser-p rest))
    (signal 'wrong-type-argument (list 'nl-llm-peg-parser-p start rest)))
  (when (eq (plist-get (nl-llm-peg-parse start "") :status) 'success)
    (error "Trigger start must not match the empty string"))
  (let ((reference (nl-llm-peg-trigger-rule
                    name (nl-llm-peg-sequence start rest))))
    (setf (nl-llm-peg-parser-trigger reference) start)
    reference))
(defun nl-llm-peg--literal-language (parser)
  "Return literal strings matched by supported trigger START parser shapes."
  (let ((kind (nl-llm-peg-parser-kind parser)) (args (nl-llm-peg-parser-args parser)))
    (pcase kind
      ('literal (list args))
      ('token-id (and (stringp (nl-llm-peg-parser-token-text parser))
                      (list (nl-llm-peg-parser-token-text parser))))
      ('choice (delete-dups (apply #'append
                                   (mapcar #'nl-llm-peg--literal-language args))))
      ('sequence
       (let ((words '("")))
         (dolist (child args)
           (let ((parts (nl-llm-peg--literal-language child)) (next nil))
             (unless parts (setq words nil))
             (dolist (prefix words)
               (dolist (part parts) (push (concat prefix part) next)))
             (setq words (nreverse next))))
         (delete-dups words)))
      ((or 'tag 'atomic) (nl-llm-peg--literal-language (if (eq kind 'tag) (cdr args) args)))
      ('schema (nl-llm-peg--literal-language (car args)))
      ('rule-ref (and (cdr args) (nl-llm-peg--literal-language (cdr args))))
      (_ nil))))

(defun nl-llm-peg--grammar-token-ids (parser)
  "Return token IDs reachable from PARSER in first-seen order."
  (let (seen ids)
    (cl-labels ((visit (node)
                  (cond
                   ((nl-llm-peg-parser-p node)
                    (unless (memq node seen)
                      (push node seen)
                      (pcase (nl-llm-peg-parser-kind node)
                        ('token-id
                         (cl-pushnew (nl-llm-peg-parser-args node) ids :test #'eql))
                        ('token-not
                         (dolist (id (nl-llm-peg-parser-args node))
                           (cl-pushnew id ids :test #'eql)))
                        (_ (visit (nl-llm-peg-parser-args node))))))
                   ((consp node) (visit (car node)) (visit (cdr node))))))
      (visit parser))
    (nreverse ids)))

(defun nl-llm-peg--grammar-trigger-rest (rule start)
  "Return RULE's parser after its START parser, when structurally available."
  (let ((body (cdr (nl-llm-peg-parser-args rule))))
    (when (and (nl-llm-peg-parser-p body)
               (eq (nl-llm-peg-parser-kind body) 'sequence)
               (eq (car (nl-llm-peg-parser-args body)) start))
      (let ((rest (cdr (nl-llm-peg-parser-args body))))
        (cond ((null rest) (nl-llm-peg-eps))
              ((null (cdr rest)) (car rest))
              (t (apply #'nl-llm-peg-sequence rest)))))))
(defun nl-llm-peg-trigger-words (parser)
  "Return literal START strings from trigger rules reachable from PARSER."
  (let ((seen nil) words)
    (cl-labels ((visit (node)
                  (when (and (nl-llm-peg-parser-p node) (not (memq node seen)))
                    (push node seen)
                    (let* ((kind (nl-llm-peg-parser-kind node))
                           (args (nl-llm-peg-parser-args node))
                           (start (nl-llm-peg-parser-trigger node)))
                      (when (nl-llm-peg-parser-p start)
                        (dolist (word (nl-llm-peg--literal-language start))
                          (push word words)))
                      (cond
                       ((eq kind 'rule-ref) (visit (cdr args)))
                       ((memq kind '(sequence choice)) (mapc #'visit args))
                       ((eq kind 'tag) (visit (cdr args)))
                       ((memq kind '(repeat atomic peek negate))
                        (visit (if (eq kind 'repeat) (car args) args)))
                       ((eq kind 'schema) (visit (car args)))
                       ((eq kind 'through) (visit (car args)) (visit (cadr args)))
                       ((eq kind 'through-branches)
                        (visit (car args))
                        (dolist (branch (cadr args)) (mapc #'visit branch))))))))
      (visit parser))
    (delete-dups (nreverse words))))
(defun nl-llm-peg-space () "Match zero or more spaces, tabs, or newlines." (nl-llm-peg--parser 'space nil))
(defun nl-llm-peg-sequence (&rest parsers) "Match PARSERS in order." (nl-llm-peg--parser 'sequence parsers))
(defun nl-llm-peg-choice (&rest parsers) "Match the first successful parser in PARSERS." (nl-llm-peg--parser 'choice parsers))
(defun nl-llm-peg--permutations (items)
  "Return all orderings of ITEMS. Intended for small grammar productions."
  (if (null items) (list nil)
    (let (result)
      (dotimes (index (length items))
        (let ((item (nth index items))
              (rest (append (cl-subseq items 0 index)
                            (cl-subseq items (1+ index)))))
          (dolist (tail (nl-llm-peg--permutations rest))
            (push (cons item tail) result))))
      result)))
(defun nl-llm-peg-permute (&rest parsers)
  "Match PARSERS in any order, expanding at most six fields like the reference."
  (if (> (length parsers) 6) (apply #'nl-llm-peg-sequence parsers)
    (apply #'nl-llm-peg-choice
           (mapcar (lambda (order) (apply #'nl-llm-peg-sequence order))
                   (nl-llm-peg--permutations parsers)))))
(defun nl-llm-peg-repeat (parser min max) "Match PARSER from MIN through MAX times; nil MAX is unbounded." (nl-llm-peg--parser 'repeat (list parser min max)))
(defun nl-llm-peg-one-or-more (parser) "Match PARSER at least once." (nl-llm-peg-repeat parser 1 nil))
(defun nl-llm-peg-zero-or-more (parser) "Match PARSER zero or more times." (nl-llm-peg-repeat parser 0 nil))
(defun nl-llm-peg-optional (parser) "Match PARSER zero or one time." (nl-llm-peg-repeat parser 0 1))
(defun nl-llm-peg-peek (parser) "Match PARSER without consuming input." (nl-llm-peg--parser 'peek parser))
(defun nl-llm-peg-negate (parser) "Succeed without consuming if PARSER fails." (nl-llm-peg--parser 'negate parser))
(defun nl-llm-peg-tag (tag parser) "Wrap PARSER in an AST node tagged TAG." (nl-llm-peg--parser 'tag (cons tag parser)))
(defun nl-llm-peg-until (delimiter) "Consume characters up to DELIMITER, without consuming it." (nl-llm-peg--parser 'until delimiter))
(defun nl-llm-peg-until-one-of (delimiters)
  "Consume characters up to the first string in DELIMITERS, without consuming it."
  (nl-llm-peg--parser 'until delimiters))
(defun nl-llm-peg-through (content delimiter &optional optional)
  "Match CONTENT through DELIMITER, including DELIMITER in the result.
When OPTIONAL is non-nil, an absent delimiter at final input is accepted."
  (when (stringp delimiter) (setq delimiter (nl-llm-peg-literal delimiter)))
  (nl-llm-peg--parser 'through (list content delimiter optional)))
(defun nl-llm-peg-through-branches (content branches &optional optional)
  "Match CONTENT followed by the first matching BRANCH.
Each BRANCH is a two-element list (DELIMITER REST); either parser may be nil.
OPTIONAL accepts CONTENT at final input when no branch matches."
  (unless (and (nl-llm-peg-parser-p content)
               (listp branches) branches
               (cl-every (lambda (branch)
                           (and (listp branch) (= (length branch) 2)
                                (or (null (car branch))
                                    (nl-llm-peg-parser-p (car branch)))
                                (or (null (cadr branch))
                                    (nl-llm-peg-parser-p (cadr branch)))))
                         branches))
    (signal 'wrong-type-argument (list 'nl-llm-peg-through-branches content branches)))
  (nl-llm-peg--parser 'through-branches (list content branches optional)))
(defun nl-llm-peg-atomic (parser)
  "Return PARSER, suppressing NEED-MORE if it cannot finish at the input end."
  (nl-llm-peg--parser 'atomic parser))
(defun nl-llm-peg-string-content (delimiter)
  "Match string content up to DELIMITER with JSON-style backslash escapes."
  (nl-llm-peg--parser 'string-content delimiter))
(defun nl-llm-peg-json () "Match one JSON value." (nl-llm-peg--parser 'json nil))
(defun nl-llm-peg-schema (parser name schema &optional raw root-schema schema-path)
  "Wrap PARSER with schema metadata NAME and SCHEMA.
RAW records the reference builder's raw mode. Parsing delegates to PARSER,
as it does in llama.cpp; grammar generation may use SCHEMA to constrain output."
  (unless (nl-llm-peg-parser-p parser)
    (signal 'wrong-type-argument (list 'nl-llm-peg-parser-p parser)))
  (nl-llm-peg--parser 'schema (list parser name schema raw
                                    (or root-schema schema)
                                    (or schema-path "#"))))

(defun nl-llm-peg--grammar-schema-ref-index (token length reference &optional path)
  "Parse array selector TOKEN with b13726 `std::stoull' behavior."
  (let ((maximum-unsigned-long-long 18446744073709551615)
        (match (string-match "\\`[ \t\n\r\f\v]*\\([+-]?\\)\\([0-9]+\\)"
                             token)))
    (unless match
      (error "JSON schema error at %s: cannot resolve $ref %s, %s is out of range"
             (or path "#") reference token))
    (let* ((negative (equal (match-string 1 token) "-"))
           (magnitude (string-to-number (match-string 2 token))))
      (when (> magnitude maximum-unsigned-long-long)
        (error "JSON schema error at %s: cannot resolve $ref %s, %s is out of range"
               (or path "#") reference token))
      (let ((index (if negative
                       (mod (- magnitude) (1+ maximum-unsigned-long-long))
                     magnitude)))
        (when (>= index length)
          (error "JSON schema error at %s: cannot resolve $ref %s, %s is out of range"
                 (or path "#") reference token))
        index))))

(defun nl-llm-peg--grammar-schema-ref-target (root reference &optional path)
  "Resolve local JSON Pointer REFERENCE from ROOT, like b13726."
  (unless (stringp reference)
    (error "JSON schema error at %s: $ref must be a string" (or path "#")))
  (unless (string-prefix-p "#/" reference)
    (error "JSON schema error at %s: unsupported $ref %s, only references into the same document are supported"
           (or path "#") reference))
  (let ((target root))
    (dolist (token (cdr (split-string (substring reference 1) "/" nil)))
      (cond
       ((and (listp target) (keywordp (car target)))
        (let ((key (intern (concat ":" token))))
          (unless (plist-member target key)
            (error "JSON schema error at %s: cannot resolve $ref %s, %s not found"
                   (or path "#") reference token))
          (setq target (plist-get target key))))
       ((or (listp target) (vectorp target))
        (let ((index (nl-llm-peg--grammar-schema-ref-index
                      token (length target) reference path)))
          (setq target (if (vectorp target) (aref target index) (nth index target)))))
       (t (error "JSON schema error at %s: cannot resolve $ref %s, %s not found"
                 (or path "#") reference token))))
    target))

(defun nl-llm-peg--grammar-schema-ref (child root reference &optional path)
  "Return a grammar rule for local schema REFERENCE from ROOT."
  (unless (stringp reference)
    (error "JSON schema error at %s: $ref must be a string" (or path "#")))
  (let* ((fragment (if (string-match "#" reference)
                       (substring reference (1+ (string-match "#" reference)))
                     reference))
         (name (concat "ref" (nl-llm-peg--grammar-rule-name fragment))))
    (unless (member name nl-llm-peg--grammar-ref-active)
      (unless (member name nl-llm-peg--grammar-seen)
        (let* ((target (nl-llm-peg--grammar-schema-ref-target root reference path))
               (nl-llm-peg--grammar-ref-active
                (cons name nl-llm-peg--grammar-ref-active))
               (expression
                (nl-llm-peg--grammar-expression
                 (nl-llm-peg-schema child name target nil root reference))))
          (unless (member name nl-llm-peg--grammar-seen)
            (push name nl-llm-peg--grammar-seen)
            (push (cons name (cons :raw expression))
                  nl-llm-peg--grammar-definitions)))))
    name))
(defun nl-llm-peg--python-rules ()
  "Build and return b13726's recursive Python value rule references."
  (let* ((value (nl-llm-peg-rule-ref "python-value"))
         (dict (nl-llm-peg-rule-ref "python-dict"))
         (array (nl-llm-peg-rule-ref "python-array"))
         (string (nl-llm-peg-rule-ref "python-string"))
         (double-string (nl-llm-peg-rule-ref "double-quoted-string"))
         (single-string (nl-llm-peg-rule-ref "single-quoted-string"))
         (number (nl-llm-peg-rule-ref "json-number"))
         (boolean (nl-llm-peg-rule-ref "python-bool"))
         (none (nl-llm-peg-rule-ref "python-none"))
         (ws (nl-llm-peg-space))
         (digits (nl-llm-peg-chars "0-9" 1 nil))
         (number-parser
          (nl-llm-peg-sequence
           (nl-llm-peg-optional (nl-llm-peg-literal "-")) digits
           (nl-llm-peg-optional (nl-llm-peg-sequence
                                 (nl-llm-peg-literal ".") digits))
           (nl-llm-peg-optional
            (nl-llm-peg-sequence
             (nl-llm-peg-choice (nl-llm-peg-literal "e") (nl-llm-peg-literal "E"))
             (nl-llm-peg-optional
              (nl-llm-peg-choice (nl-llm-peg-literal "+") (nl-llm-peg-literal "-")))
             digits))
           (nl-llm-peg-negate (nl-llm-peg-chars "0-9.eE+-" 1 1))))
         (member (nl-llm-peg-sequence string ws (nl-llm-peg-literal ":") ws value)))
    (nl-llm-peg-define-rule double-string
      (nl-llm-peg-sequence (nl-llm-peg-literal "\"")
                           (nl-llm-peg-string-content ?\") (nl-llm-peg-literal "\"")))
    (nl-llm-peg-define-rule single-string
      (nl-llm-peg-sequence (nl-llm-peg-literal "'")
                           (nl-llm-peg-string-content ?') (nl-llm-peg-literal "'")))
    (nl-llm-peg-define-rule string
      (nl-llm-peg-choice double-string single-string))
    (nl-llm-peg-define-rule number number-parser)
    (nl-llm-peg-define-rule boolean
      (nl-llm-peg-choice (nl-llm-peg-literal "True") (nl-llm-peg-literal "False")))
    (nl-llm-peg-define-rule none (nl-llm-peg-literal "None"))
    (nl-llm-peg-define-rule dict
      (nl-llm-peg-sequence
       (nl-llm-peg-literal "{") ws
       (nl-llm-peg-choice
        (nl-llm-peg-literal "}")
        (nl-llm-peg-sequence member
                             (nl-llm-peg-zero-or-more
                              (nl-llm-peg-sequence ws (nl-llm-peg-literal ",") ws member))
                             ws (nl-llm-peg-literal "}"))) ws))
    (nl-llm-peg-define-rule array
      (nl-llm-peg-sequence
       (nl-llm-peg-literal "[") ws
       (nl-llm-peg-choice
        (nl-llm-peg-literal "]")
        (nl-llm-peg-sequence value
                             (nl-llm-peg-zero-or-more
                              (nl-llm-peg-sequence (nl-llm-peg-literal ",") ws value))
                             ws (nl-llm-peg-literal "]"))) ws))
    (nl-llm-peg-define-rule value
      (nl-llm-peg-choice dict array string number boolean none))
    (list value dict array string double-string single-string number boolean none)))
(defun nl-llm-peg-python-value ()
  "Match a recursive Python value: dicts, arrays, strings, numbers, booleans, None."
  (car (nl-llm-peg--python-rules)))
(defun nl-llm-peg-python-dict () "Match a Python dictionary." (nth 1 (nl-llm-peg--python-rules)))
(defun nl-llm-peg-python-array () "Match a Python list." (nth 2 (nl-llm-peg--python-rules)))
(defun nl-llm-peg-python-string () "Match a single or double quoted Python string." (nth 3 (nl-llm-peg--python-rules)))
(defun nl-llm-peg-python-number () "Match a Python number." (nth 6 (nl-llm-peg--python-rules)))
(defun nl-llm-peg-python-bool () "Match True or False." (nth 7 (nl-llm-peg--python-rules)))
(defun nl-llm-peg-python-null () "Match Python None." (nth 8 (nl-llm-peg--python-rules)))

(defun nl-llm-peg--grammar-quote (text)
  "Quote TEXT as a GBNF string literal."
  (json-serialize text))

(defun nl-llm-peg--grammar-rule-name (name)
  "Return a safe GBNF rule name for NAME."
  (replace-regexp-in-string "[^a-zA-Z0-9-]+" "-" name))

(defun nl-llm-peg--grammar-schema-add-space ()
  "Add the b13726 schema whitespace production once."
  (unless (member "space" nl-llm-peg--grammar-seen)
    (push "space" nl-llm-peg--grammar-seen)
    (push (cons "space" (cons :raw "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}"))
          nl-llm-peg--grammar-definitions)))

(defun nl-llm-peg--grammar-schema-add-primitive (name)
  "Add NAME and the b13726 primitive dependencies to the grammar.
Return the rule name."
  (let ((rules '("value" "object" "array" "boolean" "decimal-part"
                 "integral-part" "number" "integer" "char" "string" "null"))
        (contents
         '(("value" . "object | array | string | number | boolean | null")
           ("object" . "\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"")
           ("array" . "\"[\" space ( value (\",\" space value)* )? space \"]\"")
           ("boolean" . "(\"true\" | \"false\")")
           ("decimal-part" . "[0-9]{1,16}")
           ("integral-part" . "[0] | [1-9] [0-9]{0,15}")
           ("number" . "(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?")
           ("integer" . "(\"-\"? integral-part)")
           ("char" . "[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})")
           ("string" . "\"\\\"\" char* \"\\\"\"")
           ("null" . "\"null\"")))
        (deps '(("value" "object" "array" "string" "number" "boolean" "null")
                ("object" "string" "value") ("array" "value")
                ("number" "integral-part" "decimal-part")
                ("integer" "integral-part") ("string" "char"))))
    (cl-labels ((add (rule)
                  (unless (member rule nl-llm-peg--grammar-seen)
                    (push rule nl-llm-peg--grammar-seen)
                    (dolist (dependency (cdr (assoc rule deps))) (add dependency))
                    (push (cons rule (cons :raw (cdr (assoc rule contents))))
                          nl-llm-peg--grammar-definitions))))
      (when (member name rules) (add name)))
    name))

(defun nl-llm-peg--grammar-schema-not-strings (strings name)
  "Return a b13726 GBNF string rule named NAME excluding STRINGS."
  (nl-llm-peg--grammar-schema-add-primitive "char")
  (let ((trie (list nil nil)))
    (dolist (string strings)
      (let ((node trie))
        (dolist (character (string-to-list string))
          (let ((edge (assq character (car node))))
            (unless edge
              (setq edge (cons character (list nil nil)))
              (setcar node (sort (cons edge (car node))
                                 (lambda (left right) (< (car left) (car right))))))
            (setq node (cdr edge)))
        (setcar (cdr node) t))))
    (let ((body
           (concat "[\"] ( "
                   (cl-labels ((visit
                                (node depth)
                                (when (>= depth 128)
                                  (error "JSON schema property name is longer than 128 chars"))
                                (let ((edges (car node)) (parts nil) (rejects ""))
                                  (dolist (edge edges)
                                    (let* ((character (car edge))
                                           (child (cdr edge))
                                           (text (char-to-string character)))
                                      (setq rejects (concat rejects text))
                                      (push (concat "[" text "]"
                                                    (if (car child)
                                                        (concat " (" (visit child (1+ depth)) ")")
                                                      " char+"))
                                            parts)))
                                  (when edges
                                    (push (concat "[^\"" rejects "] char*") parts))
                                  (mapconcat #'identity (nreverse parts) " | "))))
                     (visit trie 0))
                   " )" (if (car (cdr trie)) "" "?") " [\"]")))
      (unless (member name nl-llm-peg--grammar-seen)
        (push name nl-llm-peg--grammar-seen)
        (push (cons name (cons :raw body)) nl-llm-peg--grammar-definitions))
      name)))

(defun nl-llm-peg--grammar-schema-object (child name schema root-schema &optional path property-paths)
  "Build a JSON object rule for schema NAME using CHILD and SCHEMA."
  (cl-block nl-llm-peg--grammar-schema-object
   (let* ((properties (plist-get schema :properties))
         (required-value (plist-get schema :required))
         (required
          (when (or (listp required-value) (vectorp required-value))
            (cl-remove-if-not #'stringp (append required-value nil))))
         (has-additional (plist-member schema :additionalProperties))
         (additional (plist-get schema :additionalProperties))
         (pairs (cl-loop for (key value) on properties by #'cddr
                         collect (cons (if (keywordp key)
                                           (substring (symbol-name key) 1)
                                         (format "%s" key))
                                       value)))
         (required-pairs (cl-remove-if-not
                          (lambda (pair) (member (car pair) required)) pairs))
         (optional-pairs (cl-remove-if
                          (lambda (pair) (member (car pair) required)) pairs))
         (key-rules nil)
         (key-occurrences nil))
    (when (and (null pairs) (not has-additional))
      (cl-return-from nl-llm-peg--grammar-schema-object
        (nl-llm-peg--grammar-schema-add-primitive "object")))
    (when (and (null pairs) (eq additional t))
      (cl-return-from nl-llm-peg--grammar-schema-object
        (nl-llm-peg--grammar-schema-add-primitive "object")))
    (dolist (pair pairs)
      (let* ((key (car pair))
             (occurrence (or (cdr (assoc key key-occurrences)) 0))
             (value-name
              (nl-llm-peg--grammar-rule-name
               (concat name "-" key (if (= occurrence 0) ""
                                       (number-to-string (1- occurrence))))))
             (value-parser
              (nl-llm-peg-schema
               child value-name (cdr pair) nil root-schema
               (or (cdr (assoc key property-paths))
                   (concat (or path "#") "/properties/" key))))
             (value-rule (nl-llm-peg--grammar-expression value-parser))
             (kv-name
              (concat name "-" key "-kv"
                      (if (= occurrence 0) ""
                        (number-to-string (1- occurrence)))))
             (kv-expression
              (concat (nl-llm-peg--grammar-quote (json-serialize key))
                      " space \":\" space " value-rule)))
        (unless (member kv-name nl-llm-peg--grammar-seen)
          (push kv-name nl-llm-peg--grammar-seen)
          (push (cons kv-name (cons :raw kv-expression))
                nl-llm-peg--grammar-definitions))
        ;; JSON Schema allOf can contribute the same property more than once.
        ;; b13726 keeps both property positions but resolves each required rule
        ;; name through the last definition for that key.
        (setq key-rules (cl-remove key key-rules :key #'car :test #'equal))
        (push (cons key kv-name) key-rules)
        (if (assoc key key-occurrences)
            (setcdr (assoc key key-occurrences) (1+ occurrence))
          (push (cons key 1) key-occurrences))
        ))
    (setq key-rules (nreverse key-rules))
    (when (and has-additional (not (eq additional :false)) (not (null additional)))
      (let* ((sub-name (concat name (if (string-empty-p name) "" "-") "additional"))
             (value-name
              (if (eq additional t)
                  (nl-llm-peg--grammar-schema-add-primitive "value")
                (nl-llm-peg--grammar-expression
                 (nl-llm-peg-schema child (concat sub-name "-value") additional
                                    nil root-schema
                                    (concat (or path "#") "/additionalProperties")))))
             (key-name
              (if pairs
                  (nl-llm-peg--grammar-schema-not-strings
                   (mapcar #'car pairs) (concat sub-name "-k"))
                (nl-llm-peg--grammar-schema-add-primitive "string")))
             (kv-name (concat sub-name "-kv"))
             (kv-expression (concat key-name " \":\" space " value-name)))
        (unless (member kv-name nl-llm-peg--grammar-seen)
          (push kv-name nl-llm-peg--grammar-seen)
          (push (cons kv-name (cons :raw kv-expression))
                nl-llm-peg--grammar-definitions))
        (setq key-rules (append key-rules (list (cons "*" kv-name))))
        (setq optional-pairs (append optional-pairs (list (cons "*" kv-name))))))
    (let* ((required-rules
            (mapcar (lambda (pair) (cdr (assoc (car pair) key-rules))) required-pairs))
           (optional-rules
            (mapcar (lambda (pair) (cdr (assoc (car pair) key-rules))) optional-pairs))
           (required-text (mapconcat #'identity required-rules " \",\" space "))
           (optional-text
            (when optional-rules
              (cl-labels
                 ((recursive (rules first-optional)
                     (let* ((key-rule (car rules))
                            (key (car (rassoc key-rule key-rules)))
                            (part (if first-optional
                                      (concat "( \",\" space " key-rule " )"
                                              (if (equal key "*") "*" "?"))
                                    (concat key-rule
                                            (if (equal key "*")
                                                (concat " ( \",\" space " key-rule " )*")
                                              "")))))
                       (if (cdr rules)
                           (let* ((rest-name (concat name "-"
                                                     key
                                                     "-rest"))
                                  (rest-body (recursive (cdr rules) t)))
                             (unless (member rest-name nl-llm-peg--grammar-seen)
                               (push rest-name nl-llm-peg--grammar-seen)
                               (push (cons rest-name (cons :raw rest-body))
                                     nl-llm-peg--grammar-definitions))
                             (concat part " " rest-name))
                         part))))
                (mapconcat (lambda (index)
                             (recursive (nthcdr index optional-rules) nil))
                           (number-sequence 0 (1- (length optional-rules))) " | "))))
           (body (concat "\"{\" space " required-text
                         (if optional-rules
                             (concat (if required-rules " ( \",\" space ( " " (")
                                     optional-text
                                     (if required-rules " )" "") " )?")
                           "")
                         " space \"}\"")))
      body))))

(defun nl-llm-peg--grammar-schema-repeat (item minimum maximum &optional separator)
  "Build a bounded GBNF repetition of ITEM with optional SEPARATOR."
  (when (and (>= maximum 0) (> minimum maximum)) (setq maximum minimum))
  (cond
   ((= maximum 0) "")
   ((and (= minimum 0) (= maximum 1)) (concat item "?"))
   ((and (null separator) (= minimum 1) (< maximum 0)) (concat item "+"))
   ((and (null separator) (= minimum 0) (< maximum 0)) (concat item "*"))
   (separator
    (let ((body (concat item " "
                        (nl-llm-peg--grammar-schema-repeat
                         (concat "(" separator " " item ")")
                         (if (= minimum 0) 0 (1- minimum))
                         (if (< maximum 0) maximum (1- maximum))))))
      (if (= minimum 0) (concat "(" body ")?") body)))
   (t (format "%s{%d,%s}" item minimum
              (if (< maximum 0) "" maximum)))))

(defun nl-llm-peg--grammar-more-digits (minimum maximum)
  "Return b13726's grammar for a bounded count of decimal digits."
  (if (and (= minimum 1) (= maximum 1))
      "[0-9]"
    (concat "[0-9]{" (number-to-string minimum)
            (if (= minimum maximum) "" ",")
            (if (= minimum maximum) "" (if maximum (number-to-string maximum) ""))
            "}")))

(defun nl-llm-peg--grammar-digit-range (from to)
  "Return the GBNF class from digit character FROM through TO."
  (if (= from to) (format "[%c]" from) (format "[%c-%c]" from to)))

(defun nl-llm-peg--grammar-uniform-range (from to)
  "Return b13726's fixed-width decimal range grammar from FROM to TO."
  (let ((index 0) (limit (min (length from) (length to))) parts)
    (while (and (< index limit) (= (aref from index) (aref to index)))
      (setq index (1+ index)))
    (when (> index 0) (push (concat "\"" (substring from 0 index) "\"") parts))
    (when (and (< index (length from)) (< index (length to)))
      (let* ((sub-length (- (length from) index 1))
             (from-digit (aref from index))
             (to-digit (aref to index))
             (from-sub (substring from (1+ index)))
             (to-sub (substring to (1+ index)))
             (to-reached nil))
        (when (> index 0) (push " " parts))
        (if (= sub-length 0)
            (push (nl-llm-peg--grammar-digit-range from-digit to-digit) parts)
          (push "(" parts)
          (if (string-match-p "\\`0+\\'" from-sub)
              (progn
                (push (nl-llm-peg--grammar-digit-range from-digit (1- to-digit)) parts)
                (push " " parts)
                (push (nl-llm-peg--grammar-more-digits sub-length sub-length) parts))
            (progn
              (push (nl-llm-peg--grammar-digit-range from-digit from-digit) parts)
              (push " (" parts)
              (push (nl-llm-peg--grammar-uniform-range
                     from-sub (make-string sub-length ?9)) parts)
              (push ")" parts)
              (when (< from-digit (1- to-digit))
                (push " | " parts)
                (push (nl-llm-peg--grammar-digit-range
                       (1+ from-digit)
                       (if (string-match-p "\\`9+\\'" to-sub)
                           to-digit (1- to-digit))) parts)
                (push " " parts)
                (push (nl-llm-peg--grammar-more-digits sub-length sub-length) parts)
                (when (string-match-p "\\`9+\\'" to-sub)
                  (setq to-reached t)))))
          (unless to-reached
            (push " | " parts)
            (push (nl-llm-peg--grammar-digit-range to-digit to-digit) parts)
            (push " " parts)
            (push (nl-llm-peg--grammar-uniform-range
                   (make-string sub-length ?0) to-sub) parts))
          (push ")" parts))))
    (mapconcat #'identity (nreverse parts) "")))

(defun nl-llm-peg--grammar-bounded-integer-body (minimum maximum decimals top)
  "Return b13726's integer grammar body for MINIMUM and MAXIMUM."
  (let ((int-min -9223372036854775808)
        (int-max 9223372036854775807)
        (has-min (/= minimum -9223372036854775808))
        (has-max (/= maximum 9223372036854775807))
        output)
    (cond
     ((and has-min has-max)
      (if (and (< minimum 0) (< maximum 0))
          (concat "\"-\" ("
                  (nl-llm-peg--grammar-bounded-integer-body
                   (- maximum) (- minimum) decimals t) ")")
        (when (< minimum 0)
          (setq output
                (concat "\"-\" ("
                        (nl-llm-peg--grammar-bounded-integer-body 0 (- minimum) decimals t)
                        ") | ")
                minimum 0))
        (let ((low-text (number-to-string minimum))
              (high-text (number-to-string maximum)))
          (cl-loop for length from (length low-text) below (length high-text)
                   do (setq output
                            (concat output
                                    (nl-llm-peg--grammar-uniform-range
                                     low-text (make-string length ?9)) " | ")
                            low-text (concat "1" (make-string length ?0))))
          (concat output (nl-llm-peg--grammar-uniform-range low-text high-text)))))
     (has-min
      (cond
       ((< minimum 0)
        (concat "\"-\" ("
                (nl-llm-peg--grammar-bounded-integer-body int-min (- minimum) decimals nil)
                ") | [0] | [1-9] "
                (nl-llm-peg--grammar-more-digits 0 (1- decimals))))
       ((= minimum 0)
        (if top
            (concat "[0] | [1-9] "
                    (nl-llm-peg--grammar-more-digits 0 (max (1- decimals) 1)))
          (nl-llm-peg--grammar-more-digits 1 decimals)))
       ((<= minimum 9)
        (let ((character (+ ?0 minimum)) (start (if top ?1 ?0)))
          (concat
           (if (> character start)
               (concat (nl-llm-peg--grammar-digit-range start (1- character)) " "
                       (nl-llm-peg--grammar-more-digits 1 (max (1- decimals) 1)) " | ") "")
           (nl-llm-peg--grammar-digit-range character ?9) " "
           (nl-llm-peg--grammar-more-digits 0 (max (1- decimals) 1)))))
       (t
        (let* ((text (number-to-string minimum))
               (length (length text))
               (character (aref text 0))
               (less (max (1- decimals) 1)))
          (concat
           (if (> character ?1)
               (concat (nl-llm-peg--grammar-digit-range (if top ?1 ?0) (1- character)) " "
                       (nl-llm-peg--grammar-more-digits length less) " | ") "")
           (nl-llm-peg--grammar-digit-range character character) " ("
           (nl-llm-peg--grammar-bounded-integer-body
            (string-to-number (substring text 1)) int-max less nil) ")"
           (if (< character ?9)
               (concat " | " (nl-llm-peg--grammar-digit-range (1+ character) ?9) " "
                       (nl-llm-peg--grammar-more-digits (1- length) less)) ""))))))
     (has-max
      (if (>= maximum 0)
          (concat (if top "\"-\" [1-9] [0-9]{0,15} | " "")
                  (nl-llm-peg--grammar-bounded-integer-body 0 maximum decimals t))
        (concat "\"-\" ("
                (nl-llm-peg--grammar-bounded-integer-body (- maximum) int-max decimals nil)
                ")")))
     (t (error "Integer grammar needs a finite bound")))))

(defun nl-llm-peg--grammar-bounded-integer (minimum maximum)
  "Return the exact b13726 grammar for inclusive integer bounds."
  (concat "(" (nl-llm-peg--grammar-bounded-integer-body minimum maximum 16 t) ")"))

(defun nl-llm-peg--grammar-schema-format (format)
  "Register b13726's rules for string FORMAT and return its expression."
  (let ((rules
         (cond
          ((or (equal format "uuid")
               (and (stringp format)
                    (string-match-p "\\`uuid[1-5]\\'" format)))
           (list (cons "uuid"
                       "\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"")))
          ((equal format "date")
           (list (cons "date" "[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )")
                 (cons "date-string" "\"\\\"\" date \"\\\"\"")))
          ((equal format "time")
           (list (cons "time" "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )")
                 (cons "time-string" "\"\\\"\" time \"\\\"\"")))
          ((equal format "date-time")
           (list (cons "date" "[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )")
                 (cons "time" "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )")
                 (cons "date-time" "date \"T\" time")
                 (cons "date-time-string" "\"\\\"\" date-time \"\\\"\"")))
          (t nil))))
    (when rules
      (dolist (rule rules)
        (unless (member (car rule) nl-llm-peg--grammar-seen)
          (push (car rule) nl-llm-peg--grammar-seen)
          (push (cons (car rule) (cons :raw (cdr rule)))
                nl-llm-peg--grammar-definitions)))
      (caar (last rules)))))

(defun nl-llm-peg--grammar-pattern-escape-size (text position)
  "Return the b13726 GBNF escape length at POSITION in TEXT, or zero."
  (if (or (>= (1+ position) (length text))
          (/= (aref text position) ?\\))
      0
    (let* ((kind (aref text (1+ position)))
           (digits (pcase kind (?x 2) (?u 4) (?U 8) (_ 0))))
      (cond
       ((memq kind '(?t ?r ?n ?\\ ?\" ?\[ ?\] ?-)) 2)
       ((or (= digits 0) (> (+ position 2 digits) (length text))) 0)
       ((cl-loop for index from (+ position 2) below (+ position 2 digits)
                 always (string-match-p
                         "\\`[0-9a-fA-F]\\'"
                         (char-to-string (aref text index))))
        (+ 2 digits))
       (t 0)))))

(defvar nl-llm-peg--grammar-pattern-text nil)
(defvar nl-llm-peg--grammar-pattern-position 0)
(defvar nl-llm-peg--grammar-pattern-length 0)
(defvar nl-llm-peg--grammar-pattern-unsupported nil)
(defvar nl-llm-peg--grammar-pattern-invalid nil)
(defvar nl-llm-peg--grammar-pattern-name nil)
(defvar nl-llm-peg--grammar-pattern-sub-rule-ids nil)

(defun nl-llm-peg--grammar-pattern-emit (name body)
  "Add raw pattern production NAME with BODY once."
  (unless (member name nl-llm-peg--grammar-seen)
    (push name nl-llm-peg--grammar-seen)
    (push (cons name (cons :raw body)) nl-llm-peg--grammar-definitions)))

(defun nl-llm-peg--grammar-pattern-render (item)
  "Render pattern ITEM, a (TEXT . LITERAL-P) pair."
  (if (cdr item) (nl-llm-peg--grammar-quote (car item)) (car item)))

(defun nl-llm-peg--grammar-pattern-join (items)
  "Merge adjacent literal ITEMS and render them as GBNF."
  (let ((literal "") (parts nil))
    (dolist (item items)
      (if (cdr item)
          (setq literal (concat literal (car item)))
        (unless (string-empty-p literal)
          (push (nl-llm-peg--grammar-quote literal) parts)
          (setq literal ""))
        (push (car item) parts)))
    (unless (string-empty-p literal)
      (push (nl-llm-peg--grammar-quote literal) parts))
    (mapconcat #'identity (nreverse parts) " ")))

(defun nl-llm-peg--grammar-pattern-digits-p (text)
  "Return non-nil when TEXT contains only decimal digits and is nonempty."
  (and (stringp text) (> (length text) 0)
       (cl-every (lambda (character) (and (>= character ?0) (<= character ?9)))
                 (string-to-list text))))

(defun nl-llm-peg--grammar-pattern-parse (depth)
  "Parse the current regex suffix recursively at DEPTH."
  (let ((items nil) (closed nil))
    (while (and (< nl-llm-peg--grammar-pattern-position
                   nl-llm-peg--grammar-pattern-length)
                (not closed)
                (not nl-llm-peg--grammar-pattern-unsupported)
                (not nl-llm-peg--grammar-pattern-invalid))
      (let ((character (aref nl-llm-peg--grammar-pattern-text
                             nl-llm-peg--grammar-pattern-position)))
        (cond
         ((= character ?.)
          (nl-llm-peg--grammar-pattern-emit "dot" "[^\\x0A\\x0D]")
          (push (cons "dot" nil) items)
          (setq nl-llm-peg--grammar-pattern-position
                (1+ nl-llm-peg--grammar-pattern-position)))
         ((= character ?\()
          (setq nl-llm-peg--grammar-pattern-position
                (1+ nl-llm-peg--grammar-pattern-position))
          (when (and (< nl-llm-peg--grammar-pattern-position
                        nl-llm-peg--grammar-pattern-length)
                     (= (aref nl-llm-peg--grammar-pattern-text
                              nl-llm-peg--grammar-pattern-position) ??))
            (if (and (< (1+ nl-llm-peg--grammar-pattern-position)
                        nl-llm-peg--grammar-pattern-length)
                     (= (aref nl-llm-peg--grammar-pattern-text
                              (1+ nl-llm-peg--grammar-pattern-position)) ?:))
                (setq nl-llm-peg--grammar-pattern-position
                      (+ nl-llm-peg--grammar-pattern-position 2))
              (setq nl-llm-peg--grammar-pattern-unsupported t)))
          (if (> depth 127)
              (setq nl-llm-peg--grammar-pattern-unsupported t)
            (let ((inner (nl-llm-peg--grammar-pattern-parse (1+ depth))))
              (if (not (cadr inner))
                  (setq nl-llm-peg--grammar-pattern-invalid t)
                (push (cons (concat "(" (car inner) ")") nil) items)))))
         ((= character ?\))
          (if (= depth 0)
              (setq nl-llm-peg--grammar-pattern-invalid t)
            (setq nl-llm-peg--grammar-pattern-position
                  (1+ nl-llm-peg--grammar-pattern-position)
                  closed t)))
         ((memq character '(?^ ?$))
          (setq nl-llm-peg--grammar-pattern-unsupported t))
         ((= character ?\[)
          (let ((start nl-llm-peg--grammar-pattern-position) (class-end nil))
            (setq nl-llm-peg--grammar-pattern-position
                  (1+ nl-llm-peg--grammar-pattern-position))
            (while (and (< nl-llm-peg--grammar-pattern-position
                           nl-llm-peg--grammar-pattern-length)
                        (not class-end)
                        (not nl-llm-peg--grammar-pattern-unsupported))
              (if (= (aref nl-llm-peg--grammar-pattern-text
                           nl-llm-peg--grammar-pattern-position) ?\\)
                  (let ((size (nl-llm-peg--grammar-pattern-escape-size
                               nl-llm-peg--grammar-pattern-text
                               nl-llm-peg--grammar-pattern-position)))
                    (if (= size 0)
                        (setq nl-llm-peg--grammar-pattern-unsupported t)
                      (setq nl-llm-peg--grammar-pattern-position
                            (+ nl-llm-peg--grammar-pattern-position size))))
                (if (= (aref nl-llm-peg--grammar-pattern-text
                             nl-llm-peg--grammar-pattern-position) ?\])
                    (setq nl-llm-peg--grammar-pattern-position
                          (1+ nl-llm-peg--grammar-pattern-position)
                          class-end t)
                  (setq nl-llm-peg--grammar-pattern-position
                        (1+ nl-llm-peg--grammar-pattern-position)))))
            (if class-end
                (push (cons (substring nl-llm-peg--grammar-pattern-text
                                       start nl-llm-peg--grammar-pattern-position)
                            nil) items)
              (unless nl-llm-peg--grammar-pattern-unsupported
                (setq nl-llm-peg--grammar-pattern-invalid t)))))
         ((= character ?|)
          (push (cons "|" nil) items)
          (setq nl-llm-peg--grammar-pattern-position
                (1+ nl-llm-peg--grammar-pattern-position)))
         ((memq character '(?* ?+ ??))
          (if (null items)
              (setq nl-llm-peg--grammar-pattern-invalid t)
            (let ((item (pop items)))
              (push (cons (concat (nl-llm-peg--grammar-pattern-render item)
                                  (char-to-string character)) nil) items)))
          (setq nl-llm-peg--grammar-pattern-position
                (1+ nl-llm-peg--grammar-pattern-position)))
         ((= character ?{)
          (let ((end (string-search "}" nl-llm-peg--grammar-pattern-text
                                    nl-llm-peg--grammar-pattern-position)))
            (if (null end)
                (setq nl-llm-peg--grammar-pattern-unsupported t)
              (let* ((parts (split-string
                             (substring nl-llm-peg--grammar-pattern-text
                                        (1+ nl-llm-peg--grammar-pattern-position) end)
                             "," nil))
                     (item (car items))
                     (single (and (= (length parts) 1)
                                  (nl-llm-peg--grammar-pattern-digits-p (car parts))))
                     (range (and (= (length parts) 2)
                                 (or (string-empty-p (car parts))
                                     (nl-llm-peg--grammar-pattern-digits-p (car parts)))
                                 (or (string-empty-p (cadr parts))
                                     (nl-llm-peg--grammar-pattern-digits-p (cadr parts)))))
                     (minimum 0) (maximum 2147483647))
                (setq nl-llm-peg--grammar-pattern-position (1+ end))
                (if (or (null item) (not (or single range)))
                    (if item
                        (setq nl-llm-peg--grammar-pattern-unsupported t)
                      (setq nl-llm-peg--grammar-pattern-invalid t))
                  (progn
                   (if single
                      (setq minimum (string-to-number (car parts))
                            maximum minimum)
                     (progn
                       (unless (string-empty-p (car parts))
                         (setq minimum (string-to-number (car parts))))
                       (unless (string-empty-p (cadr parts))
                         (setq maximum (string-to-number (cadr parts))))))
                   (setq maximum (max minimum maximum)
                         items (cdr items))
                   (let ((rule (nl-llm-peg--grammar-pattern-render item)))
                     (unless (cdr item)
                       (let ((id (cdr (assoc rule nl-llm-peg--grammar-pattern-sub-rule-ids))))
                         (unless id
                           (setq id (format "%s-%d" nl-llm-peg--grammar-pattern-name
                                            (1+ (length nl-llm-peg--grammar-pattern-sub-rule-ids))))
                           (push (cons rule id) nl-llm-peg--grammar-pattern-sub-rule-ids)
                           (nl-llm-peg--grammar-pattern-emit id rule))
                         (setq rule id)))
                     (push
                      (cons (cond
                             ((= maximum 0) "")
                             ((and (= minimum 0) (= maximum 1)) (concat rule "?"))
                             ((and (= minimum 1) (= maximum 2147483647)) (concat rule "+"))
                             ((and (= minimum 0) (= maximum 2147483647)) (concat rule "*"))
                             (t (format "%s{%d,%s}" rule minimum
                                        (if (= maximum 2147483647) "" maximum)))) nil)
                      items))))))))
         (t
          (let ((literal ""))
            (while (and (< nl-llm-peg--grammar-pattern-position
                           nl-llm-peg--grammar-pattern-length)
                        (not nl-llm-peg--grammar-pattern-unsupported)
                        (not (memq (aref nl-llm-peg--grammar-pattern-text
                                         nl-llm-peg--grammar-pattern-position)
                                   '(?| ?. ?\( ?\) ?\[ ?\] ?{ ?} ?* ?+ ?? ?^ ?$)))
                        (or (= nl-llm-peg--grammar-pattern-position
                               (1- nl-llm-peg--grammar-pattern-length))
                            (string-empty-p literal)
                            (= (aref nl-llm-peg--grammar-pattern-text
                                     (1+ nl-llm-peg--grammar-pattern-position)) ?.)
                            (not (memq (aref nl-llm-peg--grammar-pattern-text
                                             (1+ nl-llm-peg--grammar-pattern-position))
                                       '(?| ?. ?\( ?\) ?\[ ?\] ?{ ?} ?* ?+ ?? ?^ ?$)))))
              (let ((current (aref nl-llm-peg--grammar-pattern-text
                                  nl-llm-peg--grammar-pattern-position)))
                (cond
                 ((= current ?\\)
                  (if (= (1+ nl-llm-peg--grammar-pattern-position)
                         nl-llm-peg--grammar-pattern-length)
                      (setq nl-llm-peg--grammar-pattern-invalid t)
                    (let ((next (aref nl-llm-peg--grammar-pattern-text
                                      (1+ nl-llm-peg--grammar-pattern-position))))
                      (if (memq next '(?^ ?$ ?. ?\[ ?\] ?\( ?\) ?| ?{ ?} ?* ?+ ??))
                          (setq literal (concat literal (char-to-string next))
                                nl-llm-peg--grammar-pattern-position
                                (+ nl-llm-peg--grammar-pattern-position 2))
                        (let ((size (nl-llm-peg--grammar-pattern-escape-size
                                     nl-llm-peg--grammar-pattern-text
                                     nl-llm-peg--grammar-pattern-position)))
                          (if (= size 0)
                              (setq nl-llm-peg--grammar-pattern-unsupported t)
                            (setq literal
                                  (concat literal
                                          (substring nl-llm-peg--grammar-pattern-text
                                                     nl-llm-peg--grammar-pattern-position
                                                     (+ nl-llm-peg--grammar-pattern-position size)))
                                  nl-llm-peg--grammar-pattern-position
                                  (+ nl-llm-peg--grammar-pattern-position size))))))))
                 ((= current ?\")
                  (setq literal (concat literal "\\\"")
                        nl-llm-peg--grammar-pattern-position
                        (1+ nl-llm-peg--grammar-pattern-position)))
                 (t
                  (setq literal (concat literal (char-to-string current))
                        nl-llm-peg--grammar-pattern-position
                        (1+ nl-llm-peg--grammar-pattern-position))))))
            (if (not (string-empty-p literal))
                (push (cons literal t) items)
              (unless (or nl-llm-peg--grammar-pattern-unsupported
                          nl-llm-peg--grammar-pattern-invalid)
                (setq nl-llm-peg--grammar-pattern-unsupported t))))))))
    (list (nl-llm-peg--grammar-pattern-join (nreverse items)) closed)))

(defun nl-llm-peg--grammar-schema-pattern (pattern name)
  "Translate anchored regular expression PATTERN to a GBNF string rule NAME."
  (if (not (and (stringp pattern) (>= (length pattern) 2)
                (= (aref pattern 0) ?^)
                (= (aref pattern (1- (length pattern))) ?$)))
      (progn
        (nl-llm-peg--grammar-schema-add-primitive "string")
        "string")
    (let ((nl-llm-peg--grammar-pattern-text (substring pattern 1 -1))
          (nl-llm-peg--grammar-pattern-position 0)
          (nl-llm-peg--grammar-pattern-length (- (length pattern) 2))
          (nl-llm-peg--grammar-pattern-unsupported nil)
          (nl-llm-peg--grammar-pattern-invalid nil)
          (nl-llm-peg--grammar-pattern-name name)
          (nl-llm-peg--grammar-pattern-sub-rule-ids nil)
          (rules-before nl-llm-peg--grammar-definitions)
          (seen-before nl-llm-peg--grammar-seen))
      (let ((body (nl-llm-peg--grammar-pattern-parse 0)))
        (cond
         (nl-llm-peg--grammar-pattern-unsupported
          (setq nl-llm-peg--grammar-definitions rules-before
                nl-llm-peg--grammar-seen seen-before)
          (nl-llm-peg--grammar-schema-add-primitive "string")
          "string")
         (nl-llm-peg--grammar-pattern-invalid (error "Invalid pattern %s" pattern))
         ((< nl-llm-peg--grammar-pattern-position
             nl-llm-peg--grammar-pattern-length)
          (error "Invalid pattern %s" pattern))
         (t (concat "\"\\\"\" (" (car body) ") \"\\\"\"")))))))

(defun nl-llm-peg--grammar-schema-int32 (value)
  "Convert integer VALUE with the b13726 `get<int>' width behavior."
  (let ((unsigned (mod value 4294967296)))
    (if (>= unsigned 2147483648) (- unsigned 4294967296) unsigned)))

(defun nl-llm-peg--grammar-schema-count (schema key default &optional path)
  "Read non-negative integer schema count KEY, defaulting to DEFAULT."
  (if (not (plist-member schema key))
      default
    (let ((value (plist-get schema key)))
      (unless (and (integerp value)
                   (>= (nl-llm-peg--grammar-schema-int32 value) 0))
        (error "JSON schema error at %s: %s must be a non-negative integer"
               (or path "#")
               (substring (symbol-name key) 1)))
      (nl-llm-peg--grammar-schema-int32 value))))

(defun nl-llm-peg--grammar-schema-array (child name schema root-schema &optional path)
  "Build an array schema rule NAME from CHILD and SCHEMA."
  (let* ((items (if (plist-member schema :items)
                    (plist-get schema :items)
                  (plist-get schema :prefixItems)))
         (tuple-p (or (vectorp items)
                      (and (listp items) (not (keywordp (car items)))))))
    (if tuple-p
        (let ((rules
               (let ((item-list (append items nil)) (result nil))
                 (cl-loop for item in (reverse item-list)
                          for index downfrom (1- (length item-list))
                          do (push
                              (nl-llm-peg--grammar-expression
                               (nl-llm-peg-schema
                                child (format "%s-tuple-%d" name index) item
                                nil root-schema
                                (format "%s/%s/%d" (or path "#")
                                        (if (plist-member schema :items)
                                            "items" "prefixItems") index)))
                              result))
                 result)))
          (concat "\"[\" space "
                  (mapconcat #'identity rules " \",\" space ")
                  " space \"]\""))
      (let* ((item-name (concat name "-item"))
             (item-rule (nl-llm-peg--grammar-expression
                         (nl-llm-peg-schema
                          child item-name items nil root-schema
                          (concat (or path "#") "/"
                                  (if (plist-member schema :items)
                                      "items" "prefixItems")))))
             (minimum (nl-llm-peg--grammar-schema-count schema :minItems 0 path))
             (maximum (nl-llm-peg--grammar-schema-count schema :maxItems -1 path)))
        (concat "\"[\" space "
                (nl-llm-peg--grammar-schema-repeat
                 item-rule minimum maximum
                 (concat (nl-llm-peg--grammar-quote ",") " space"))
                " space \"]\"")))))

(defun nl-llm-peg--grammar-expression (parser)
  "Serialize PARSER as a GBNF expression, registering referenced rules."
  (let ((kind (nl-llm-peg-parser-kind parser))
        (args (nl-llm-peg-parser-args parser)))
    (pcase kind
      ('eps "\"\"")
      ('start "\"\"")
      ('end "\"\"")
      ;; b13726 drops PEG lookahead from the generated GBNF.
      ('peek "")
      ('negate "")
      ('literal (nl-llm-peg--grammar-quote args))
      ('any ".")
      ('space "[ \\t\\n\\r]*")
      ('string-content
       (let ((delimiter (char-to-string args)))
         (concat "([^" delimiter "\\\\] | "
                 (nl-llm-peg--grammar-quote "\\") " ["
                 delimiter "\\\\/bfnrt] | "
                 (nl-llm-peg--grammar-quote "\\u") " [0-9a-fA-F]"
                 " [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])*")))
      ('chars
       (let ((body (concat "[" (car args) "]"))
             (minimum (nth 1 args)) (maximum (nth 2 args)))
         (cond ((and (= minimum 0) (null maximum)) (concat body "*"))
               ((and (= minimum 1) (null maximum)) (concat body "+"))
               ((and (= minimum 0) (equal maximum 1)) (concat body "?"))
               (t (nl-llm-peg--grammar-bounded
                   body minimum (or maximum minimum))))))
      ('token-set
       (if (cadr args)
           (if (cl-every (lambda (text) (= (length text) 1)) (car args))
               (nl-llm-peg--grammar-char-class
                (mapcar (lambda (text) (aref text 0)) (car args)) t)
             (error "Negated multi-character token-set cannot be represented as GBNF"))
         (concat "(" (mapconcat #'nl-llm-peg--grammar-quote (car args) " | ") ")")))
      ('token-not (nl-llm-peg--grammar-token-set args t))
      ('through-branches
       (let* ((content (nl-llm-peg--grammar-expression (nth 0 args)))
              (alternatives
               (mapcar (lambda (branch)
                         (mapconcat #'nl-llm-peg--grammar-expression
                                    (delq nil (copy-sequence branch)) " "))
                       (nth 1 args)))
              (suffix (concat "(" (mapconcat (lambda (item)
                                                (if (equal item "") "\"\"" item))
                                              alternatives " | ") ")")))
         (concat content " " (if (nth 2 args) (concat suffix "?") suffix))))
      ('token-id (concat "<[" (number-to-string args) "]>"))
      ('until
       (let* ((delimiters (if (stringp args) (list args) args))
              (key (mapconcat #'identity (sort (copy-sequence delimiters) #'string<) "|"))
              (name (concat "until-" (substring (secure-hash 'sha1 key) 0 10))))
         (unless (and delimiters (cl-every #'stringp delimiters))
           (error "GBNF until requires literal delimiters"))
         (unless (member name nl-llm-peg--grammar-seen)
           (push name nl-llm-peg--grammar-seen)
           (push (cons name (list :until delimiters)) nl-llm-peg--grammar-definitions))
         name))
      ('through
       (let ((content (nl-llm-peg--grammar-expression (nth 0 args)))
             (delimiter (nl-llm-peg--grammar-expression (nth 1 args))))
         (if (nth 2 args)
             (concat "(" content " " delimiter " | " content ")")
           (concat content " " delimiter))))
      ('sequence
       (let ((parts (delq nil
                          (mapcar (lambda (child)
                                    (let ((value (nl-llm-peg--grammar-expression child)))
                                      (unless (string-empty-p value) value)))
                                  args))))
         (if parts (mapconcat #'identity parts " ") "\"\"")))
      ('choice
       (let ((parts (delq nil
                          (mapcar (lambda (child)
                                    (let ((value (nl-llm-peg--grammar-expression child)))
                                      (unless (string-empty-p value) value)))
                                  args))))
         (cond ((null parts) "")
               ((null (cdr parts)) (car parts))
               (t (concat "(" (mapconcat #'identity parts " | ") ")")))))
      ('repeat
       (let ((child (nl-llm-peg--grammar-expression (car args)))
             (minimum (cadr args)) (maximum (nth 2 args)))
         (cond ((and (= minimum 0) (null maximum)) (concat "(" child ")*"))
               ((and (= minimum 1) (null maximum)) (concat "(" child ")+"))
               ((and (= minimum 0) (equal maximum 1)) (concat "(" child ")?"))
               ((and maximum (> maximum 32)) (error "Bounded GBNF repeat exceeds 32"))
               (t (nl-llm-peg--grammar-bounded child minimum (or maximum minimum))))))
      ('tag (nl-llm-peg--grammar-expression (cdr args)))
      ('atomic (nl-llm-peg--grammar-expression args))
      ('schema
       (nl-llm-peg--grammar-schema-add-space)
       (let* ((name (nl-llm-peg--grammar-rule-name (cadr args)))
              (raw-schema (nth 2 args))
              (schema (if (memq raw-schema '(t :false)) nil raw-schema))
              (false-schema (eq raw-schema :false))
              (any-schema (or (null raw-schema) (eq raw-schema t)))
              (root-schema (or (nth 4 args) raw-schema))
              (schema-path (or (nth 5 args) "#"))
              (ref-present (plist-member schema :$ref))
              (reference (plist-get schema :$ref))
              (type (plist-get schema :type))
              (explicit-alternative-key
               (and (not (plist-member schema :properties))
                    (cond ((plist-member schema :oneOf) :oneOf)
                          ((plist-member schema :anyOf) :anyOf))))
              (explicit-alternative-value
               (and explicit-alternative-key
                    (plist-get schema explicit-alternative-key)))
              (invalid-alternative
               (and explicit-alternative-key
                    (cond
                     ((or (null explicit-alternative-value)
                          (not (or (listp explicit-alternative-value)
                                   (vectorp explicit-alternative-value))))
                      'not-array)
                     ((and (vectorp explicit-alternative-value)
                           (= (length explicit-alternative-value) 0))
                      'empty))))
              (type-list
               (and (not (stringp type))
                    (or (listp type) (vectorp type))
                    (append type nil)))
              (empty-type-array
               (and (vectorp type) (= (length type) 0)))
              (invalid-type
               (and type (not (or (stringp type) (listp type) (vectorp type)))))
              (invalid-type-name
               (and (stringp type)
                    (not (member type
                                 '("string" "number" "integer" "boolean" "null"
                                   "array" "object")))))
              (alternatives
               (or (and explicit-alternative-key
                        (not invalid-alternative)
                        (append explicit-alternative-value nil))
                   (and type-list
                        (let ((index 0))
                          (dolist (item type-list)
                            (unless (stringp item)
                              (error "JSON schema error at %s/type/%d: type must be a string or an array of strings"
                                     schema-path index))
                            (setq index (1+ index)))
                          (mapcar (lambda (item)
                                    (plist-put (copy-sequence schema) :type item))
                                  type-list)))))
              (all-of (plist-get schema :allOf))
              (numeric-all-of
               (and (listp all-of)
                    (cl-remove-if
                     (lambda (part)
                       (or (memq part '(t :false))
                           (plist-member part :anyOf)
                           (plist-member part :oneOf)))
                     all-of)))
              (single-all-of (and (listp all-of) (= (length all-of) 1)))
              (all-of-objects
               (and (listp all-of)
                    (cl-some
                     (lambda (part)
                       (plist-get part :properties))
                     all-of)))
              (merged-all-of-object
               (when all-of-objects
                 (let ((properties nil) (required nil))
                   (dolist (part all-of)
                     (when (plist-get part :properties)
                       (let ((part-properties (plist-get part :properties)))
                       (setq properties (append properties part-properties))
                       (cl-loop for (key _value) on part-properties by #'cddr
                                do (cl-pushnew
                                    (if (keywordp key)
                                        (substring (symbol-name key) 1)
                                      (format "%s" key))
                                    required :test #'equal)))))
                   (list :type "object" :properties properties
                         :required (nreverse required)))))
              (merged-all-of-object-paths
               (when all-of-objects
                 (let ((paths nil) (index 0))
                   (dolist (part all-of)
                     (let ((part-properties (plist-get part :properties)))
                       (cl-loop for (key _value) on part-properties by #'cddr
                                for property = (if (keywordp key)
                                                   (substring (symbol-name key) 1)
                                                 (format "%s" key))
                                do (push
                                    (cons property
                                          (format "%s/allOf/%d/properties/%s"
                                                  schema-path index property))
                                    paths)))
                     (setq index (1+ index)))
                   (nreverse paths))))
              (all-of-enums
               (and (listp all-of) all-of
                    (cl-every (lambda (part) (plist-member part :enum)) all-of)))
              (merged-all-of-enum
               (when all-of-enums
                 (let ((entries nil))
                   (dolist (value (plist-get (car all-of) :enum))
                     (let ((encoded (json-serialize value)))
                       (when (and
                              (cl-every
                               (lambda (part)
                                 (cl-some
                                  (lambda (candidate)
                                    (equal encoded (json-serialize candidate)))
                                  (plist-get part :enum)))
                               (cdr all-of))
                              (not (assoc encoded entries)))
                         (push (cons encoded value) entries))))
                   (mapcar #'cdr (sort entries
                                       (lambda (a b) (string< (car a) (car b))))))))
              (all-of-integers
               (and (listp all-of) (> (length all-of) 1)
                    numeric-all-of
                    (cl-every
                     (lambda (part)
                       (member (plist-get part :type) '("integer" "number")))
                     numeric-all-of)
                    (cl-some (lambda (part)
                               (equal (plist-get part :type) "integer"))
                             numeric-all-of)))
              (all-of-numbers
               (and (listp all-of) (> (length all-of) 1)
                    numeric-all-of
                    (cl-every (lambda (part)
                                (equal (plist-get part :type) "number"))
                              numeric-all-of)))
              (merged-integer-minimum
               (when all-of-integers
                 (let ((minimum -9223372036854775808))
                   (dolist (part all-of)
                     (when (equal (plist-get part :type) "integer")
                       (setq minimum
                             (max minimum
                                  (if (plist-member part :minimum)
                                      (ceiling (plist-get part :minimum))
                                    -9223372036854775808)))))
                   minimum)))
              (merged-integer-maximum
               (when all-of-integers
                 (let ((maximum 9223372036854775807))
                   (dolist (part all-of)
                     (when (equal (plist-get part :type) "integer")
                       (setq maximum
                             (min maximum
                                  (if (plist-member part :maximum)
                                      (floor (plist-get part :maximum))
                                    9223372036854775807)))))
                   maximum)))
              (all-of-generic
               (and (listp all-of) (> (length all-of) 1)
                    (not all-of-objects)
                    (not (and all-of-enums merged-all-of-enum))
                    (not all-of-integers)
                    (not all-of-numbers)))
              (constant (plist-member schema :const))
              (enum-present (plist-member schema :enum))
              (enum (plist-get schema :enum))
              (invalid-enum
               (and enum-present
                    (or (null enum)
                        (not (or (listp enum) (vectorp enum)))
                        (and (vectorp enum) (= (length enum) 0)))))
              (object-schema (or (equal type "object")
                                 (and (null type)
                                      (or (plist-member schema :properties)
                                          (and (plist-member schema :additionalProperties)
                                               (not (eq (plist-get schema :additionalProperties)
                                                        t)))))))
              (invalid-properties
               (and object-schema (plist-member schema :properties)
                    (not (listp (plist-get schema :properties)))))
              (invalid-additional
               (and object-schema (plist-member schema :additionalProperties)
                    (let ((additional (plist-get schema :additionalProperties)))
                      (not (or (eq additional t) (eq additional :false)
                               (listp additional))))))
              (array-schema
               (or (and (equal type "array")
                        (or (plist-member schema :items)
                            (plist-member schema :prefixItems)
                            (plist-member schema :minItems)
                            (plist-member schema :maxItems)))
                   (and (null type)
                        (or (plist-member schema :items)
                            (plist-member schema :prefixItems)))))
              (min-length
               (if (integerp (plist-get schema :minLength))
                   (nl-llm-peg--grammar-schema-int32
                    (plist-get schema :minLength)) 0))
              (max-length
               (if (integerp (plist-get schema :maxLength))
                   (nl-llm-peg--grammar-schema-int32
                    (plist-get schema :maxLength)) -1))
              (string-bounds
               (and (or (equal type "string") (null type))
                    (or (plist-member schema :minLength)
                        (plist-member schema :maxLength))))
              (string-schema
               (or (and (equal type "string")
                        (not (plist-member schema :allOf)))
                   (and (null type)
                        (not object-schema)
                        (not (plist-member schema :allOf))
                        (not array-schema)
                        (or (plist-member schema :pattern)
                            (plist-member schema :minLength)
                            (plist-member schema :maxLength)
                            (plist-member schema :format)))))
              (invalid-pattern
               (and string-schema (plist-member schema :pattern)
                    (not (stringp (plist-get schema :pattern)))))
              (invalid-format
               (and string-schema (plist-member schema :format)
                    (not (stringp (plist-get schema :format)))))
              (invalid-string-count-key
               (and string-schema
                    (cond
                     ((and (plist-member schema :minLength)
                           (not (and (integerp (plist-get schema :minLength))
                                     (>= (nl-llm-peg--grammar-schema-int32
                                          (plist-get schema :minLength)) 0)))) :minLength)
                     ((and (plist-member schema :maxLength)
                           (not (and (integerp (plist-get schema :maxLength))
                                     (>= (nl-llm-peg--grammar-schema-int32
                                          (plist-get schema :maxLength)) 0)))) :maxLength))))
              (invalid-integer-bound-key
               (and (equal type "integer")
                    (cond
                     ((and (plist-member schema :minimum)
                           (not (numberp (plist-get schema :minimum)))) :minimum)
                     ((and (not (plist-member schema :minimum))
                           (plist-member schema :exclusiveMinimum)
                           (not (numberp (plist-get schema :exclusiveMinimum))))
                      :exclusiveMinimum)
                     ((and (plist-member schema :maximum)
                           (not (numberp (plist-get schema :maximum)))) :maximum)
                     ((and (not (plist-member schema :maximum))
                           (plist-member schema :exclusiveMaximum)
                           (not (numberp (plist-get schema :exclusiveMaximum))))
                      :exclusiveMaximum))))
              (integer-bounds
               (and (equal type "integer")
                    (or (plist-member schema :minimum)
                        (plist-member schema :maximum)
                        (plist-member schema :exclusiveMinimum)
                        (plist-member schema :exclusiveMaximum))))
              (pattern-present
               (and (equal type "string")
                    (plist-member schema :pattern)
                    (stringp (plist-get schema :pattern))))
              (format-expression
               (and (not pattern-present)
                    (equal type "string")
                    (stringp (plist-get schema :format))
                    (nl-llm-peg--grammar-schema-format
                     (plist-get schema :format))))
              (expression
               (cond
                (false-schema
                 (error "JSON schema error at %s: false schema is not supported"
                        schema-path))
                (ref-present
                 (nl-llm-peg--grammar-schema-ref
                  (car args) root-schema reference schema-path))
                (invalid-alternative
                 (error "JSON schema error at %s/%s: %s"
                        schema-path
                        (substring (symbol-name explicit-alternative-key) 1)
                        (if (eq invalid-alternative 'empty)
                            "must not be empty"
                          "must be an array of schemas")))
                (alternatives
                 (let (branch-names)
                   (cl-loop for branch in (reverse alternatives)
                            for index downfrom (1- (length alternatives))
                            do (push
                                (nl-llm-peg--grammar-expression
                                 (nl-llm-peg-schema
                                  (car args) (format "%s-%d" (cadr args) index) branch
                                  nil root-schema
                                  (format "%s/%s/%d" schema-path
                                          (if explicit-alternative-key
                                              (substring
                                               (symbol-name explicit-alternative-key) 1)
                                            "type")
                                          index)))
                                branch-names))
                   (mapconcat #'identity branch-names " | ")))
                (empty-type-array
                 (error "JSON schema error at %s: type must not be empty"
                        schema-path))
                (all-of-objects
                 (let ((nl-llm-peg--grammar-seen nil)
                       (nl-llm-peg--grammar-definitions nil)
                       (index 0))
                   (dolist (part all-of)
                     (nl-llm-peg--grammar-expression
                      (nl-llm-peg-schema
                       (car args) (format "%s-allOf-%d" name index) part
                       nil root-schema
                       (format "%s/allOf/%d" schema-path index)))
                     (setq index (1+ index))))
                 (nl-llm-peg--grammar-schema-object
                  (car args) name merged-all-of-object root-schema
                  schema-path merged-all-of-object-paths))
                ((and all-of-enums merged-all-of-enum)
                 (concat "(" (mapconcat
                               (lambda (value)
                                 (nl-llm-peg--grammar-quote
                                  (json-serialize value)))
                               merged-all-of-enum " | ") ")"))
                (all-of-integers
                 (when (> merged-integer-minimum merged-integer-maximum)
                   (error "allOf has an empty numeric range"))
                 (nl-llm-peg--grammar-bounded-integer
                  merged-integer-minimum merged-integer-maximum))
                (all-of-numbers
                 (nl-llm-peg--grammar-expression
                  (nl-llm-peg-schema (car args) name (car all-of)
                                     nil root-schema (concat schema-path "/allOf/0"))))
                (all-of-generic "\"{\" space \"}\"")
                (single-all-of
                 (nl-llm-peg--grammar-expression
                  (nl-llm-peg-schema (car args) name (car all-of)
                                     nil root-schema (concat schema-path "/allOf/0"))))
                (constant
                 (nl-llm-peg--grammar-quote (json-serialize (plist-get schema :const))))
                (invalid-enum
                 (error "JSON schema error at %s: enum must be a non-empty array"
                        schema-path))
                (enum-present
                 (concat "(" (mapconcat
                              (lambda (value)
                                (nl-llm-peg--grammar-quote (json-serialize value)))
                              enum " | ") ")"))
                (invalid-type-name
                 (error "JSON schema error at %s: unrecognized type %s"
                        schema-path type))
                (invalid-type
                 (error "JSON schema error at %s: type must be a string or an array of strings"
                        schema-path))
                (invalid-properties
                 (error "JSON schema error at %s: properties must be an object"
                        schema-path))
                (invalid-additional
                 (error "JSON schema error at %s: additionalProperties must be a boolean or a schema"
                        schema-path))
                (invalid-pattern
                 (error "JSON schema error at %s: pattern must be a string"
                        schema-path))
                (invalid-format
                 (error "JSON schema error at %s: format must be a string"
                        schema-path))
                (invalid-string-count-key
                 (error "JSON schema error at %s: %s must be a non-negative integer"
                        schema-path
                        (substring (symbol-name invalid-string-count-key) 1)))
                (invalid-integer-bound-key
                 (error "JSON schema error at %s: %s must be a number"
                        schema-path
                        (substring (symbol-name invalid-integer-bound-key) 1)))
                (type-list
               (mapconcat #'nl-llm-peg--grammar-schema-add-primitive
                          type-list " | "))
                (object-schema
                 (nl-llm-peg--grammar-schema-object
                  (car args) name schema root-schema schema-path))
                (array-schema
                 (if (or (plist-member schema :items)
                         (plist-member schema :prefixItems))
                     (nl-llm-peg--grammar-schema-array
                      (car args) name schema root-schema schema-path)
                   (nl-llm-peg--grammar-schema-count
                    schema :minItems 0 schema-path)
                   (nl-llm-peg--grammar-schema-count
                    schema :maxItems -1 schema-path)
                   (nl-llm-peg--grammar-schema-add-primitive "array")))
                (pattern-present
                 (nl-llm-peg--grammar-schema-pattern
                  (plist-get schema :pattern) name))
                (format-expression format-expression)
                (string-bounds
                 (nl-llm-peg--grammar-schema-add-primitive "char")
                 (let ((repeat (cond
                                ((and (= min-length 0) (= max-length 1)) "char?")
                                ((and (= min-length 1) (< max-length 0)) "char+")
                                ((and (= min-length 0) (< max-length 0)) "char*")
                                ((= max-length 0) "\"\"")
                                (t (format "char{%d,%s}" min-length
                                           (if (< max-length 0) "" max-length))))))
                   (concat (nl-llm-peg--grammar-quote "\"") " " repeat " "
                           (nl-llm-peg--grammar-quote "\""))))
                (integer-bounds
                 (nl-llm-peg--grammar-bounded-integer
                  (if (plist-member schema :minimum)
                      (ceiling (plist-get schema :minimum))
                    (if (plist-member schema :exclusiveMinimum)
                        (1+ (floor (plist-get schema :exclusiveMinimum)))
                      -9223372036854775808))
                  (if (plist-member schema :maximum)
                      (floor (plist-get schema :maximum))
                    (if (plist-member schema :exclusiveMaximum)
                        (1- (ceiling (plist-get schema :exclusiveMaximum)))
                      9223372036854775807))))
                ((member type '("string" "number" "integer" "boolean" "null" "array"))
                 (nl-llm-peg--grammar-schema-add-primitive type))
                (t (nl-llm-peg--grammar-schema-add-primitive "value")))))
         (cond
          ((equal format-expression "uuid") "uuid")
          (all-of-objects
           (unless (member name nl-llm-peg--grammar-seen)
             (push name nl-llm-peg--grammar-seen)
             (push (cons name (cons :raw expression))
                   nl-llm-peg--grammar-definitions)
             name))
          ((and all-of-enums merged-all-of-enum)
           (unless (member name nl-llm-peg--grammar-seen)
             (push name nl-llm-peg--grammar-seen)
             (push (cons name (cons :raw expression))
                   nl-llm-peg--grammar-definitions)
             name))
          (all-of-integers
           (unless (member name nl-llm-peg--grammar-seen)
             (push name nl-llm-peg--grammar-seen)
             (push (cons name (cons :raw expression))
                   nl-llm-peg--grammar-definitions)
             name))
          (all-of-generic
           (unless (member name nl-llm-peg--grammar-seen)
             (push name nl-llm-peg--grammar-seen)
             (push (cons name (cons :raw expression))
                   nl-llm-peg--grammar-definitions)
             name))
          (all-of-numbers expression)
          (single-all-of name)
          ((or alternatives all-of-objects
               (and all-of-enums merged-all-of-enum)
               all-of-integers
               all-of-generic
               constant enum-present type-list string-bounds integer-bounds
               format-expression pattern-present ref-present
               object-schema array-schema any-schema)
           (unless (member name nl-llm-peg--grammar-seen)
             (push name nl-llm-peg--grammar-seen)
             (push (cons name (cons :raw expression))
                   nl-llm-peg--grammar-definitions)
             name))
          ((member type '("string" "number" "integer" "boolean" "null" "array"))
           type)
          (t (nl-llm-peg--grammar-schema-add-primitive "value")))))
      ('rule-ref
       (let* ((name (nl-llm-peg--grammar-rule-name (car args)))
              (body (cdr args)))
         (unless body (error "Undefined PEG rule: %s" (car args)))
         (when (nl-llm-peg-parser-trigger parser)
           (cl-pushnew parser nl-llm-peg--grammar-triggers :test #'eq))
         (unless (member name nl-llm-peg--grammar-seen)
           (push name nl-llm-peg--grammar-seen)
           (push (cons name body) nl-llm-peg--grammar-definitions))
         name))
      ('json
       (unless (member "json-value" nl-llm-peg--grammar-seen)
         (push "json-value" nl-llm-peg--grammar-seen)
         (setq nl-llm-peg--grammar-definitions
               (append nl-llm-peg--grammar-definitions
                       (list (cons "json-value" 'json-value)
                             (cons "json-object" 'json-object)
                             (cons "json-array" 'json-array)))))
       "json-value")
      (_ (error "PEG kind %S has no GBNF representation" kind)))))

(defun nl-llm-peg--grammar-bounded (expression minimum maximum)
  "Return a bounded repetition expression for EXPRESSION."
  (when (> maximum 32) (error "Bounded GBNF repeat exceeds 32"))
  (let (alternatives)
    (cl-loop for count from minimum to maximum do
             (push (if (= count 0) "\"\""
                     (mapconcat (lambda (_) expression) (number-sequence 1 count) " "))
                   alternatives))
    (if (= (length alternatives) 1) (car alternatives)
      (concat "(" (mapconcat #'identity (nreverse alternatives) " | ") ")"))))

(defun nl-llm-peg--grammar-definition (name body)
  "Return the GBNF definition for NAME and parser BODY."
  (cond
   ((and (consp body) (eq (car body) :raw) (stringp (cdr body)))
    (concat name " ::= " (cdr body) "\n"))
   ((and (consp body) (eq (car body) :until))
    (nl-llm-peg--grammar-until-definition name (cadr body)))
   (t (pcase body
    ('json-value
     (concat name " ::= json-object | json-array | string | number | \"true\" | \"false\" | \"null\"\n"))
    ('json-object
     (concat name " ::= \"{\" ws (string ws \":\" ws json-value (ws \",\" ws string ws \":\" ws json-value)*)? ws \"}\"\n"))
    ('json-array
     (concat name " ::= \"[\" ws (json-value (ws \",\" ws json-value)*)? ws \"]\"\n"))
    (_ (concat name " ::= " (nl-llm-peg--grammar-expression body) "\n"))))))

(defun nl-llm-peg--grammar-start-patterns (parser)
  "Return symbol sequences matched by scanner START PARSER, or nil.
Symbols are character integers or (:token . ID) pairs."
  (let ((kind (nl-llm-peg-parser-kind parser))
        (args (nl-llm-peg-parser-args parser)))
    (pcase kind
      ('literal (list (string-to-list args)))
      ('token-id (list (list (cons :token args))))
      ('choice (delete-dups
                (apply #'append (mapcar #'nl-llm-peg--grammar-start-patterns args))))
      ('sequence
       (let ((patterns (list nil)))
         (dolist (child args)
           (let ((parts (nl-llm-peg--grammar-start-patterns child)) (next nil))
             (unless parts (setq patterns nil))
             (dolist (prefix patterns)
               (dolist (part parts) (push (append prefix part) next)))
             (setq patterns (nreverse next))))
         (delete-dups patterns)))
      ('tag (nl-llm-peg--grammar-start-patterns (cdr args)))
      ('atomic (nl-llm-peg--grammar-start-patterns args))
      ('schema (nl-llm-peg--grammar-start-patterns (car args)))
      ('rule-ref (and (cdr args) (nl-llm-peg--grammar-start-patterns (cdr args))))
      (_ nil))))

(defun nl-llm-peg--grammar-symbol-less-p (left right)
  "Return non-strict trie ordering for grammar symbols LEFT and RIGHT."
  (let ((left-token (consp left)) (right-token (consp right)))
    (if (eq left-token right-token)
        (< (if left-token (cdr left) left) (if right-token (cdr right) right))
      (not left-token))))

(defun nl-llm-peg--grammar-char-class (chars &optional negate)
  "Serialize codepoints CHARS as a GBNF class, optionally NEGATEd."
  (concat (if negate "[^" "[")
          (mapconcat (lambda (char)
                       (cond ((memq char '(?- ?\] ?\[ ?\\))
                              (concat "\\" (char-to-string char)))
                             ((= char ?\n) "\\n") ((= char ?\t) "\\t")
                             ((= char ?\r) "\\r")
                             ((< char #x20) (format "\\x%02X" char))
                             ((<= char #x7e) (char-to-string char))
                             ((<= char #xff) (format "\\x%02X" char))
                             ((<= char #xffff) (format "\\u%04X" char))
                             (t (format "\\U%08X" char)))) chars "") "]"))

(defun nl-llm-peg--grammar-token-set (ids &optional negate)
  "Serialize numeric token IDS as a compact GBNF set, optionally NEGATEd."
  (let ((sorted (sort (delete-dups (copy-sequence ids)) #'<)) (parts nil))
    (while sorted
      (let ((first (pop sorted)) (last-id nil))
        (setq last-id first)
        (while (and sorted (= (car sorted) (1+ last-id)))
          (setq last-id (pop sorted)))
        (push (if (= first last-id) (number-to-string first)
                (format "%d-%d" first last-id)) parts)))
    (concat (if negate "!<[" "<[") (mapconcat #'identity (nreverse parts) ",") "]>")))

(defun nl-llm-peg--grammar-symbol-alternatives (symbols &optional next)
  "Serialize SYMBOLS as GBNF alternatives, optionally followed by NEXT."
  (let ((chars nil) (tokens nil))
    (dolist (symbol symbols)
      (if (consp symbol) (push (cdr symbol) tokens) (push symbol chars)))
    (let ((tail (if next (concat " " next) "")))
      (delq nil (list (and chars
                           (concat (nl-llm-peg--grammar-char-class (sort chars #'<)) tail))
                      (and tokens
                           (concat (nl-llm-peg--grammar-token-set (nreverse tokens)) tail)))))))

(defun nl-llm-peg--grammar-scan-root (parser triggers names starts)
  "Build the b13726 Aho-Corasick lazy scanner for TRIGGERS and STARTS."
  (let* ((capacity (1+ (apply #'+ (mapcar (lambda (start)
                                             (apply #'+ (mapcar #'length
                                                                (nl-llm-peg--grammar-start-patterns start))))
                                           starts))))
         (nodes (make-vector capacity nil)) (node-count 1)
         (token-ids (nl-llm-peg--grammar-token-ids parser))
         (failures (make-vector capacity 0)) (matches (make-vector capacity nil))
         (queue nil) (order nil) (alphabet nil) (definitions nil))
    (aset nodes 0 (vector nil nil))
    (cl-labels
        ((children (node) (aref (aref nodes node) 0))
         (child (node symbol)
           (cdr (assoc symbol (children node))))
         (extend (node symbol)
           (or (child node symbol)
               (let ((new node-count))
                 (setq node-count (1+ node-count))
                 (aset nodes new (vector nil nil))
                 (aset (aref nodes node) 0
                       (cons (cons symbol new) (children node)))
                 new)))
         (advance (state symbol)
           (let ((next (child state symbol)))
             (while (and (> state 0) (null next))
               (setq state (aref failures state) next (child state symbol)))
             (or next 0)))
         (state-name (state)
           (if (= state 0) "trigger" (format "trigger-%02d" state)))
         (add-group (groups destination symbol)
           (let ((entry (assq destination groups)))
             (if entry (setcdr entry (cons symbol (cdr entry)))
               (push (cons destination (list symbol)) groups))
             groups)))
      (cl-loop for rule in triggers for start in starts for name in names do
               (let* ((rest (nl-llm-peg--grammar-trigger-rest rule start))
                      (variants (nl-llm-peg--grammar-start-patterns start))
                      (rest-name (concat name "-rest")))
                 (unless (and rest variants)
                   (error "Trigger %s has no literal/token scanner start" name))
                 (push (cons rest-name rest) nl-llm-peg--grammar-definitions)
                 (push rest-name nl-llm-peg--grammar-seen)
                 (nl-llm-peg--grammar-expression rest)
                 (dolist (pattern variants)
                   (when (null pattern) (error "Trigger start must not be empty"))
                   (let ((node 0))
                     (dolist (symbol pattern) (setq node (extend node symbol)))
                     (let ((owner (aref (aref nodes node) 1)))
                       (when (and owner (not (equal owner rest-name)))
                         (error "Trigger rules share a start pattern"))
                       (aset (aref nodes node) 1 rest-name))))))
      (setq nl-llm-peg--grammar-definitions
            (cl-remove-if (lambda (definition) (member (car definition) names))
                          nl-llm-peg--grammar-definitions))
      (let* ((rest-names (mapcar (lambda (name) (concat name "-rest")) names))
             (rest-definitions (delq nil (mapcar
                                          (lambda (name)
                                            (assoc name nl-llm-peg--grammar-definitions))
                                          rest-names))))
        (setq nl-llm-peg--grammar-definitions
              (append rest-definitions
                      (cl-remove-if (lambda (definition)
                                      (member (car definition) rest-names))
                                    nl-llm-peg--grammar-definitions))))
      (dotimes (node node-count)
        (dolist (entry (children node)) (cl-pushnew (car entry) alphabet :test #'equal)))
      (setq alphabet (sort alphabet #'nl-llm-peg--grammar-symbol-less-p))
      (setq queue (list 0))
      (while queue
        (let ((node (pop queue)))
          (push node order)
          (dolist (entry (sort (copy-sequence (children node))
                               (lambda (a b)
                                 (nl-llm-peg--grammar-symbol-less-p (car a) (car b)))))
            (let ((symbol (car entry)) (destination (cdr entry)))
              (when (> node 0)
                (let ((fallback (aref failures node)))
                  (while (and (> fallback 0) (null (child fallback symbol)))
                    (setq fallback (aref failures fallback)))
                  (let ((next (child fallback symbol)))
                    (aset failures destination (if (and next (/= next destination)) next 0)))))
              (setq queue (append queue (list destination)))))))
      (setq order (nreverse order))
      (dolist (node order)
                (let ((pattern (aref (aref nodes node) 1)))
          (aset matches node
                (or pattern (and (> node 0) (aref matches (aref failures node)))))))
      (dotimes (state node-count)
        (unless (aref matches state)
          (let ((completing-to nil) (buckets nil) (specific-chars nil)
                (specific-tokens nil) (alternatives nil))
            (dolist (symbol alphabet)
              (let* ((destination (advance state symbol))
                     (pattern (aref matches destination)))
                (cond (pattern
                       (setq completing-to (add-group completing-to destination symbol))
                       (if (consp symbol) (cl-pushnew (cdr symbol) specific-tokens)
                         (cl-pushnew symbol specific-chars)))
                      ((/= destination 0)
                       (setq buckets (add-group buckets destination symbol))
                       (if (consp symbol) (cl-pushnew (cdr symbol) specific-tokens)
                         (cl-pushnew symbol specific-chars))))))
            (dolist (group (sort completing-to (lambda (a b) (< (car a) (car b)))))
              (let ((rest-list nil) (matched (car group)))
                (while (>= matched 0)
                  (let ((pattern (aref (aref nodes matched) 1)))
                    (when pattern (cl-pushnew pattern rest-list :test #'equal)))
                  (if (= matched 0) (setq matched -1)
                    (setq matched (aref failures matched))))
                (dolist (alt (nl-llm-peg--grammar-symbol-alternatives
                              (cdr group)
                              (if (= (length rest-list) 1) (car rest-list)
                                (concat "(" (mapconcat #'identity (nreverse rest-list) " | ") ")"))))
                  (push alt alternatives))))
            (dolist (group (sort buckets (lambda (a b) (< (car a) (car b)))))
              (dolist (alt (nl-llm-peg--grammar-symbol-alternatives
                            (cdr group) (state-name (car group))))
                (push alt alternatives)))
            (let* ((token-only (cl-every #'consp alphabet))
                   (other-tokens (cl-remove-if (lambda (id) (memq id specific-tokens))
                                               token-ids))
                   (fallback (if token-only
                                 (nl-llm-peg--grammar-token-set specific-tokens t)
                               (let ((chars (if specific-chars
                                                (nl-llm-peg--grammar-char-class
                                                 (sort (copy-sequence specific-chars) #'<) t)
                                              ".")))
                                 (if other-tokens
                                     (concat "(" chars " | "
                                             (nl-llm-peg--grammar-token-set other-tokens) ")")
                                   chars)))))
              (push (concat fallback " " (state-name 0)) alternatives)
              (push (cons (state-name state)
                          (cons :raw (concat "| "
                                             (mapconcat #'identity (nreverse alternatives) " | "))))
                    definitions)))))
      (setq definitions (nreverse definitions))
      (setq nl-llm-peg--grammar-definitions
            (append nl-llm-peg--grammar-definitions definitions))
      "trigger")))

(defun nl-llm-peg--grammar-until-definition (name delimiter)
  "Return GBNF rules excluding DELIMITER or DELIMITERS as substrings."
  (let* ((delimiters (if (stringp delimiter) (list delimiter) delimiter))
         (prefixes (list "")) (alphabet nil) (rules nil))
    (unless (and delimiters (cl-every (lambda (item) (and (stringp item) (> (length item) 0))) delimiters))
      (error "GBNF until requires nonempty literal delimiters"))
    (dolist (item delimiters)
      (setq alphabet (append alphabet (string-to-list item)))
      (cl-loop for size from 1 below (length item) do
               (push (substring item 0 size) prefixes)))
    (setq prefixes (delete-dups prefixes)
          alphabet (delete-dups alphabet))
    (let ((class (nl-llm-peg--grammar-char-class alphabet t)))
      (cl-loop for prefix in prefixes for state from 0 do
               (let ((edges nil))
                 (dolist (char alphabet)
                   (let ((candidate (concat prefix (char-to-string char))))
                     (unless (member candidate delimiters)
                       (let ((next ""))
                         (dolist (possible prefixes)
                           (when (and (> (length possible) (length next))
                                      (<= (length possible) (length candidate))
                                      (string= possible
                                               (substring candidate
                                                          (- (length candidate)
                                                             (length possible)))))
                             (setq next possible)))
                         (push (cons char (or (cl-position next prefixes :test #'equal) 0))
                               edges)))))
                 (push (concat name "-" (number-to-string state) " ::= \"\" | "
                               class " " name "-0"
                               (mapconcat
                                (lambda (edge)
                                  (concat " | " (nl-llm-peg--grammar-quote
                                                  (char-to-string (car edge)))
                                          " " name "-" (number-to-string (cdr edge))))
                                (nreverse edges) "") "\n") rules)))
    (concat name " ::= " name "-0\n" (apply #'concat (nreverse rules))))))

(defun nl-llm-peg-grammar (parser &optional lazy)
  "Return GBNF for supported PARSER combinators.
Tags and atomic nodes are erased. `until' accepts literal delimiters.
`through' serializes its content and delimiter. Lookahead is rejected because
plain GBNF cannot preserve that PEG behavior. LAZY uses trigger rules as root."
  (unless (nl-llm-peg-parser-p parser)
    (signal 'wrong-type-argument (list 'nl-llm-peg-parser-p parser)))
  (let* ((nl-llm-peg--grammar-definitions nil)
         (nl-llm-peg--grammar-seen nil)
         (nl-llm-peg--grammar-triggers nil)
         (nl-llm-peg--grammar-ref-active nil)
         (root (nl-llm-peg--grammar-expression parser))
         (rules nil))
    (when (and lazy nl-llm-peg--grammar-triggers)
      (let* ((triggers (nreverse nl-llm-peg--grammar-triggers))
             (names (mapcar (lambda (rule)
                              (nl-llm-peg--grammar-rule-name
                               (car (nl-llm-peg-parser-args rule)))) triggers))
             (starts (mapcar #'nl-llm-peg-parser-trigger triggers)))
        (cond
         ((cl-some #'nl-llm-peg-parser-p starts)
          (unless (cl-every #'nl-llm-peg-parser-p starts)
            (let ((missing (cl-position-if-not #'nl-llm-peg-parser-p starts)))
              (error "Trigger rule without a start in a scanning grammar: %s"
                     (nth missing names))))
          (setq root (nl-llm-peg--grammar-scan-root
                      parser triggers names starts)))
         ((cl-some #'nl-llm-peg-parser-p starts)
          (let* ((words (delete-dups
                         (apply #'append (mapcar #'nl-llm-peg--literal-language starts))))
                 (prefix (and words
                              (nl-llm-peg--grammar-expression
                               (nl-llm-peg-until-one-of words)))))
            (setq root (if prefix
                           (concat prefix " (" (mapconcat #'identity names " | ")
                                   " | \"\")")
                         (mapconcat #'identity names " | ")))))
         (t (setq root (mapconcat #'identity names " | "))))))
    (while nl-llm-peg--grammar-definitions
      (let ((definition (pop nl-llm-peg--grammar-definitions)))
        (push (nl-llm-peg--grammar-definition (car definition) (cdr definition)) rules)))
    (concat "root ::= " root "\n"
            (apply #'concat (nreverse rules))
            (if (member "string" nl-llm-peg--grammar-seen) ""
              "string ::= \"\\\"\" ([^\"\\\\] | \"\\\\\" [\"\\\\/bfnrt\"] | \"\\\\u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])* \"\\\"\"\n")
            (if (member "number" nl-llm-peg--grammar-seen) ""
              "number ::= \"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n")
            "ws ::= [ \\t\\n\\r]*\n")))
(defun nl-llm-peg-quoted-string () "Match a single or double quoted string." (nl-llm-peg--parser 'quoted-string nil))
(defun nl-llm-peg-chars (classes &optional min max)
  "Match characters in CLASSES, MIN to MAX times.
CLASSES is a regexp character class body such as `a-zA-Z0-9_'."
  (nl-llm-peg--parser 'chars
                      (list classes (if (null min) 1 min) max
                            (concat "[" classes "]"))))

(defun nl-llm-peg--result (status start end &optional nodes partial)
  (list :status status :start start :end end :nodes nodes :partial partial))

(defun nl-llm-peg--run (parser text pos partial depth)
  (if (> depth 256)
      (nl-llm-peg--result 'fail pos pos)
    (let* ((kind (nl-llm-peg-parser-kind parser))
           (args (nl-llm-peg-parser-args parser))
           (length (length text)))
      (pcase kind
        ('eps (nl-llm-peg--result 'success pos pos))
        ('start (if (= pos 0) (nl-llm-peg--result 'success pos pos)
                  (nl-llm-peg--result 'fail pos pos)))
        ('end (if (= pos length) (nl-llm-peg--result 'success pos pos)
                (nl-llm-peg--result 'fail pos pos)))
        ('literal
         (let ((wanted args) (available (- length pos)))
           (cond ((and (<= (length wanted) available)
                       (string= wanted (substring text pos (+ pos (length wanted)))))
                  (nl-llm-peg--result 'success pos (+ pos (length wanted))))
                 ((and partial (< available (length wanted))
                       (string= (substring wanted 0 available) (substring text pos length)))
                  (nl-llm-peg--result 'need-more pos length nil t))
                 (t (nl-llm-peg--result 'fail pos pos)))))
        ('token-id
         (let ((token (and nl-llm-peg--token-ids
                           (< pos (length nl-llm-peg--token-ids))
                           (if (vectorp nl-llm-peg--token-ids)
                               (aref nl-llm-peg--token-ids pos)
                             (nth pos nl-llm-peg--token-ids)))))
           (cond
            ((>= pos length)
             (nl-llm-peg--result (if partial 'need-more 'fail) pos pos nil partial))
            ((not (equal token args)) (nl-llm-peg--result 'fail pos pos))
            (t (let ((end (1+ pos)))
                 (while (and (< end length)
                             (let ((next (if (vectorp nl-llm-peg--token-ids)
                                             (and (< end (length nl-llm-peg--token-ids))
                                                  (aref nl-llm-peg--token-ids end))
                                           (nth end nl-llm-peg--token-ids))))
                               (or (null next) (eql next -1))))
                   (setq end (1+ end)))
                 (nl-llm-peg--result 'success pos end))))))
        ('token-not
         (let ((token (and nl-llm-peg--token-ids
                           (< pos (length nl-llm-peg--token-ids))
                           (if (vectorp nl-llm-peg--token-ids)
                               (aref nl-llm-peg--token-ids pos)
                             (nth pos nl-llm-peg--token-ids)))))
           (cond
            ((>= pos length)
             (nl-llm-peg--result (if partial 'need-more 'fail) pos pos nil partial))
            ((or (null token) (eql token -1) (memq token args))
             (nl-llm-peg--result 'fail pos pos))
            (t (let ((end (1+ pos)))
                 (while (and (< end length)
                             (let ((next (if (vectorp nl-llm-peg--token-ids)
                                             (and (< end (length nl-llm-peg--token-ids))
                                                  (aref nl-llm-peg--token-ids end))
                                           (nth end nl-llm-peg--token-ids))))
                               (or (null next) (eql next -1))))
                   (setq end (1+ end)))
                 (nl-llm-peg--result 'success pos end))))))
        ('rule-ref
         (let* ((body (cdr args))
                (result (if body
                            (nl-llm-peg--run body text pos partial (1+ depth))
                          (error "Undefined PEG rule: %s" (car args))))
                (end (plist-get result :end)))
           (if (eq (plist-get result :status) 'fail)
               result
             (nl-llm-peg--result
              (plist-get result :status) pos end
              (list (list :rule (car args) :start pos :end end
                          :text (substring text pos end)
                          :children (plist-get result :nodes)
                          :invalid-utf8
                          (cl-loop for range in nl-llm-peg--invalid-utf8-ranges
                                   when (and (>= (plist-get range :char-pos) pos)
                                             (< (plist-get range :char-pos) end))
                                   collect (list :pos (plist-get range :pos)
                                                 :length (plist-get range :length)))
                          :partial (eq (plist-get result :status) 'need-more)))
              (eq (plist-get result :status) 'need-more)))))
        ('token-set
         (let ((rest (car args)) (negate (cadr args)) (matched nil) matched-end pending)
           (while (and rest (not matched) (not pending))
             (let ((r (nl-llm-peg--run (nl-llm-peg-literal (pop rest))
                                       text pos partial (1+ depth))))
               (when (eq (plist-get r :status) 'success)
                 (setq matched t matched-end (plist-get r :end)))
               (when (eq (plist-get r :status) 'need-more) (setq pending t))))
           (cond
            ((and negate matched) (nl-llm-peg--result 'fail pos pos))
            ((and negate pending) (nl-llm-peg--result 'need-more pos length nil t))
            (negate (if (< pos length) (nl-llm-peg--result 'success pos (1+ pos))
                      (nl-llm-peg--result (if partial 'need-more 'fail) pos pos nil partial)))
            (matched (nl-llm-peg--result 'success pos matched-end))
            (pending (nl-llm-peg--result 'need-more pos length nil t))
            (t (nl-llm-peg--result 'fail pos pos)))))
        ('any (if (< pos length) (nl-llm-peg--result 'success pos (1+ pos))
                (nl-llm-peg--result (if partial 'need-more 'fail) pos pos nil partial)))
        ('space
         (let ((end pos))
           (while (and (< end length) (memq (aref text end) '(32 9 10 13))) (setq end (1+ end)))
           (nl-llm-peg--result 'success pos end)))
        ('chars
         (let* ((minimum (nth 1 args)) (maximum (nth 2 args))
                (end pos) (regexp (nth 3 args)))
           (while (and (< end length) (or (null maximum) (< (- end pos) maximum))
                       (string-match-p regexp (char-to-string (aref text end))))
             (setq end (1+ end)))
           (cond ((>= (- end pos) minimum) (nl-llm-peg--result 'success pos end))
                 ((and partial (= end length)) (nl-llm-peg--result 'need-more pos end nil t))
                 (t (nl-llm-peg--result 'fail pos pos)))))
        ('sequence
           (let ((cursor pos) (nodes nil) (state 'success) (failed nil)
                 (failure-end pos) (stopped nil))
           (dolist (child args)
               (unless stopped
               (let ((r (nl-llm-peg--run child text cursor partial (1+ depth))))
                 (if (eq (plist-get r :status) 'fail)
                       (setq failed t stopped t state 'fail
                             failure-end (plist-get r :end))
                   (setq cursor (plist-get r :end))
                   (dolist (node (plist-get r :nodes))
                     (push node nodes))
                     (when (eq (plist-get r :status) 'need-more)
                       (setq state 'need-more stopped t))))))
           (nl-llm-peg--result state pos (if failed failure-end cursor)
                               (if failed nil (nreverse nodes)) (eq state 'need-more))))
        ('choice
         (let ((rest args) (answer nil))
           (while (and rest (null answer))
             (let ((r (nl-llm-peg--run (pop rest) text pos partial (1+ depth))))
               (unless (eq (plist-get r :status) 'fail) (setq answer r))))
           (or answer (nl-llm-peg--result 'fail pos pos))))
        ('repeat
         (let* ((child (nth 0 args)) (minimum (nth 1 args)) (maximum (nth 2 args))
                (cursor pos) (count 0) (nodes nil) (pending nil) stop)
           (while (and (< cursor length) (not stop)
                       (or (null maximum) (< count maximum)))
             (let ((r (nl-llm-peg--run child text cursor partial (1+ depth))))
               (pcase (plist-get r :status)
                 ('fail (setq stop t))
                 ('need-more (setq pending r stop t))
                 (_ (if (= cursor (plist-get r :end)) (setq stop t)
                      (setq cursor (plist-get r :end) count (1+ count))
                      (dolist (node (plist-get r :nodes))
                        (push node nodes)))))))
           (cond (pending
                  (nl-llm-peg--result
                   'need-more pos (plist-get pending :end)
                   (append (nreverse nodes) (plist-get pending :nodes)) t))
                 ((< count minimum)
                  (nl-llm-peg--result
                   (if (and partial (= cursor length)) 'need-more 'fail)
                   pos cursor nil (and partial (= cursor length))))
                 (t (nl-llm-peg--result 'success pos cursor (nreverse nodes))))))
        ((or 'peek 'negate)
         (let* ((r (nl-llm-peg--run args text pos partial (1+ depth)))
                (status (plist-get r :status)))
           (cond ((eq status 'need-more) (nl-llm-peg--result 'need-more pos pos nil t))
                 ((if (eq kind 'peek) (eq status 'success) (eq status 'fail))
                  (nl-llm-peg--result 'success pos pos))
                 (t (nl-llm-peg--result 'fail pos pos)))))
        ('until
         (let* ((delimiters (if (stringp args) (list args) args))
                (found nil))
           (dolist (delimiter delimiters)
             (let ((at (string-match (regexp-quote delimiter) text pos)))
               (when (and at (or (null found) (< at found))) (setq found at))))
           (dolist (delimiter delimiters)
             (let ((maximum (min (1- (length delimiter)) (- length pos))))
               (cl-loop for size from maximum downto 1 do
                        (let ((at (- length size)))
                          (when (and (or (null found) (< at found))
                                     (string= (substring text at length)
                                              (substring delimiter 0 size)))
                            (setq found at))))))
           (cond (found (nl-llm-peg--result 'success pos found))
                 (partial (nl-llm-peg--result 'need-more pos length nil t))
                 (t (nl-llm-peg--result 'success pos length)))))
        ('through
         (let* ((content (nl-llm-peg--run (nth 0 args) text pos partial (1+ depth)))
                (optional (nth 2 args)))
           (if (not (eq (plist-get content :status) 'success))
               content
             (let* ((delimiter (nl-llm-peg--run (nth 1 args) text
                                               (plist-get content :end)
                                               partial (1+ depth)))
                    (delimiter-status (plist-get delimiter :status)))
               (cond
                ((eq delimiter-status 'success)
                 (nl-llm-peg--result
                  'success pos (plist-get delimiter :end)
                  (append (plist-get content :nodes) (plist-get delimiter :nodes))))
                ((eq delimiter-status 'need-more)
                 (nl-llm-peg--result 'need-more pos (plist-get delimiter :end)
                                     (append (plist-get content :nodes)
                                             (plist-get delimiter :nodes)) t))
                ((and optional (= (plist-get content :end) length))
                 (nl-llm-peg--result (if partial 'need-more 'success) pos length
                                     (plist-get content :nodes) partial))
                (t (nl-llm-peg--result 'fail pos (plist-get delimiter :end))))))))
        ('through-branches
         (let* ((content (nl-llm-peg--run (nth 0 args) text pos partial (1+ depth)))
                (branches (nth 1 args)) (optional (nth 2 args))
                (content-end (plist-get content :end)) (answer nil))
           (if (not (eq (plist-get content :status) 'success))
               content
             (dolist (branch branches)
               (unless answer
                 (let* ((delimiter-parser (car branch)) (rest-parser (cadr branch))
                        (delimiter (if delimiter-parser
                                       (nl-llm-peg--run delimiter-parser text content-end
                                                        partial (1+ depth))
                                     (nl-llm-peg--result 'success content-end content-end)))
                        (delimiter-status (plist-get delimiter :status)))
                   (unless (eq delimiter-status 'fail)
                     (let* ((rest (if (and rest-parser
                                           (eq delimiter-status 'success))
                                      (nl-llm-peg--run rest-parser text
                                                       (plist-get delimiter :end)
                                                       partial (1+ depth))
                                    (nl-llm-peg--result delimiter-status
                                                        (plist-get delimiter :end)
                                                        (plist-get delimiter :end))))
                            (status (plist-get rest :status)))
                       (unless (eq status 'fail)
                         (setq answer
                               (nl-llm-peg--result
                                status pos (plist-get rest :end)
                                (append (plist-get content :nodes)
                                        (plist-get delimiter :nodes)
                                        (plist-get rest :nodes))
                                (eq status 'need-more)))))))))
             (or answer
                 (if (and optional (= content-end length))
                     (nl-llm-peg--result (if partial 'need-more 'success) pos content-end
                                         (plist-get content :nodes) partial)
                   (nl-llm-peg--result 'fail pos content-end))))))
        ('atomic
         (let ((r (nl-llm-peg--run args text pos partial (1+ depth))))
           (if (eq (plist-get r :status) 'need-more)
               (nl-llm-peg--result 'need-more pos (plist-get r :end) nil t)
             r)))
        ('string-content
         (let ((delimiter args) (scan pos) status end)
           (while (and (< scan length) (null status))
             (let ((char (aref text scan)))
               (cond
                ((= char delimiter) (setq status 'success end scan))
                ((= char ?\\)
                  (let ((save scan) (next (1+ scan)))
                    (cond
                     ((>= next length)
                      (setq status (if partial 'need-more 'fail) end save))
                     ((memq (aref text next) (list delimiter ?\\ ?/ ?b ?f ?n ?r ?t))
                      (setq scan (+ scan 2)))
                     ((= (aref text next) ?u)
                      (let ((cursor (+ scan 2)) (count 0) invalid)
                        (while (and (< cursor length) (< count 4) (not invalid))
                          (unless (string-match-p "\\`[0-9a-fA-F]\\'"
                                                  (char-to-string (aref text cursor)))
                            (setq invalid t))
                          (setq cursor (1+ cursor) count (1+ count)))
                        (cond
                         (invalid (setq status 'fail end pos))
                         ((< count 4)
                          (setq status (if partial 'need-more 'fail) end save))
                         (t (setq scan cursor)))))
                     (t (setq status 'fail end pos)))))
                (t (setq scan (1+ scan))))))
           (unless status
             (setq status (if partial 'need-more 'fail) end scan))
           (nl-llm-peg--result status pos (or end scan) nil (eq status 'need-more))))
        ('quoted-string
         (if (>= pos length)
             (if partial
                 (let ((child (list :tag "double-quoted-string" :start pos :end pos
                                    :text "" :children nil :partial t)))
                   (nl-llm-peg--result 'need-more pos pos
                                       (list (list :tag "quoted-string" :start pos :end pos
                                                   :text "" :children (list child)
                                                   :partial t)) t))
               (nl-llm-peg--result 'fail pos pos))
           (let ((quote (aref text pos)))
             (if (not (memq quote '(?\" ?'))) (nl-llm-peg--result 'fail pos pos)
               (let* ((child-rule (if (= quote ?\") "double-quoted-string"
                                    "single-quoted-string"))
                      (content (nl-llm-peg--run (nl-llm-peg-string-content quote)
                                                text (1+ pos) partial (1+ depth)))
                      (content-status (plist-get content :status))
                      (content-end (plist-get content :end)))
                 (cond
                  ((eq content-status 'fail)
                   (nl-llm-peg--result 'fail pos pos))
                  ((eq content-status 'need-more)
                   (let* ((finish content-end)
                          (child (list :tag child-rule :start pos :end finish
                                       :text (substring text pos finish) :children nil
                                       :partial t)))
                     (nl-llm-peg--result
                      'need-more pos finish
                      (list (list :tag "quoted-string" :start pos :end finish
                                  :text (substring text pos finish) :children (list child)
                                  :partial t)) t)))
                  ((and (< content-end length) (= (aref text content-end) quote))
                   (let* ((finish (1+ content-end))
                          (child (list :tag child-rule :start pos :end finish
                                       :text (substring text pos finish) :children nil
                                       :partial nil)))
                     (nl-llm-peg--result
                      'success pos finish
                      (list (list :tag "quoted-string" :start pos :end finish
                                  :text (substring text pos finish) :children (list child)
                                  :partial nil)))))
                  (t (nl-llm-peg--result 'fail pos content-end))))))))
        ('json (nl-llm-peg--parse-json text pos partial))
        ('schema (nl-llm-peg--run (car args) text pos partial (1+ depth)))
        ('tag
         (let* ((tag (car args)) (r (nl-llm-peg--run (cdr args) text pos partial (1+ depth)))
                (end (plist-get r :end))
                (node (list :tag tag :start pos :end end :text (substring text pos end)
                            :children (plist-get r :nodes)
                            :invalid-utf8
                            (cl-loop for range in nl-llm-peg--invalid-utf8-ranges
                                     when (and (>= (plist-get range :char-pos) pos)
                                               (< (plist-get range :char-pos) end))
                                     collect (list :pos (plist-get range :pos)
                                                   :length (plist-get range :length)))
                            :partial (eq (plist-get r :status) 'need-more))))
           (if (eq (plist-get r :status) 'fail) r
             (nl-llm-peg--result (plist-get r :status) pos end (list node) (plist-get r :partial)))))
        (_ (error "Unknown PEG parser kind: %S" kind))))))

(defun nl-llm-peg--public-invalid-utf8 (ranges)
  "Return public byte offset and length plists from normalized RANGES."
  (mapcar (lambda (range) (list :pos (plist-get range :pos)
                                :length (plist-get range :length))) ranges))

(defun nl-llm-peg-parse (parser text &optional partial start token-ids)
  "Parse TEXT with PARSER, returning a status plist.
PARTIAL enables NEED-MORE results at an unfinished input boundary; START is
the initial character offset. TOKEN-IDS is a per-character list or vector,
with nil or -1 for ordinary characters. The result has :status, :start, :end,
:nodes."
  (unless (and (nl-llm-peg-parser-p parser) (stringp text))
    (signal 'wrong-type-argument (list 'nl-llm-peg-parser-p parser)))
  (let* ((normalized (nl-llm-peg--normalize-utf8 text partial))
         (text (car normalized))
         (nl-llm-peg--invalid-utf8-ranges (cadr normalized))
         (result (let ((nl-llm-peg--token-ids token-ids))
                   (nl-llm-peg--run parser text (or start 0) partial 0))))
    (plist-put result :invalid-utf8
               (nl-llm-peg--public-invalid-utf8 nl-llm-peg--invalid-utf8-ranges))))

(defun nl-llm-peg--json-end (text start)
  "Return the end of a balanced JSON container in TEXT, from START."
  (let ((open (aref text start)) (depth 0) (in-string nil) (escape nil) (i start) end)
    (while (and (< i (length text)) (null end))
      (let ((ch (aref text i)))
        (cond (escape (setq escape nil))
              ((and in-string (= ch ?\\)) (setq escape t))
              ((= ch ?\") (setq in-string (not in-string)))
              ((not in-string)
               (cond ((memq ch '(?{ ?\[)) (setq depth (1+ depth)))
                     ((memq ch '(?} ?\])) (setq depth (1- depth))
                      (when (= depth 0) (setq end (1+ i))))))))
      (setq i (1+ i)))
    (when (and end (or (and (= open ?{) (= (aref text (1- end)) ?}))
                       (and (= open ?\[) (= (aref text (1- end)) ?\])))) end)))

(defun nl-llm-peg--json-prefix-valid-p (text pos)
  "Return non-nil when TEXT from POS can be completed into a JSON value."
  (let ((tail (substring text pos)) (stack nil) (quoted nil) (escaped nil)
        (quote-start nil) (i 0))
    (while (< i (length tail))
      (let ((char (aref tail i)))
        (cond (escaped (setq escaped nil))
              ((and quoted (= char ?\\)) (setq escaped t))
              ((= char ?\")
               (if quoted (setq quoted nil)
                 (setq quoted t quote-start i)))
              ((not quoted)
               (cond ((= char ?{) (push ?} stack))
                     ((= char ?\[) (push ?\] stack))
                     ((and stack (= char (car stack))) (pop stack))))))
      (setq i (1+ i)))
    (let* ((trim-end (length tail))
           (fixed tail) trimmed)
      (while (and (> trim-end 0)
                  (memq (aref tail (1- trim-end)) '(32 9 10 13)))
        (setq trim-end (1- trim-end)))
      (setq trimmed (substring tail 0 trim-end))
      (when (and (not quoted) (> trim-end 0)
                 (= (aref trimmed (1- trim-end)) ?,))
        (setq fixed (substring trimmed 0 (1- trim-end))
              trimmed (substring fixed 0 (length fixed))))
      (when (and (not quoted) (> (length trimmed) 0)
                 (= (aref trimmed (1- (length trimmed))) ?:))
        (setq fixed (concat trimmed "null") trimmed (concat trimmed "null")))
      (when (and (not quoted) (> (length trimmed) 0)
                 (= (aref trimmed (1- (length trimmed))) ?.))
        (setq fixed (concat trimmed "0")))
      (when (and (not quoted)
                 (string-match "[^][{},: \t\n\r]*\\'" trimmed)
                 (nl-llm-peg--json-number-prefix-p (match-string 0 trimmed))
                 (string-match-p "\\(?:-\\|[eE][+-]?\\)\\'" (match-string 0 trimmed)))
        (setq fixed (concat trimmed "0")))
      (when (and (eq (car stack) ?}) quote-start
                 (or quoted (and (> (length trimmed) quote-start)
                                 (= (aref trimmed (1- (length trimmed))) ?\")))
                 (let ((before (string-trim-right (substring tail 0 quote-start))))
                   (and (> (length before) 0)
                        (memq (aref before (1- (length before))) '(?{ ?,)))))
        (setq fixed (concat (if quoted (concat fixed "\"") fixed) ":null")
              quoted nil))
      (or (condition-case nil
              (progn
                (ignore (json-parse-string
                         (concat fixed (if escaped "\"\""
                                         (if quoted "\"" ""))
                                 (apply #'string stack))))
                t)
            (error nil))
          (and (not quoted)
                 (string-match "[[:alpha:]]+\\'" trimmed)
                 (let* ((token (match-string 0 trimmed))
                        (begin (match-beginning 0))
                        (boundary (or (= begin 0)
                                      (memq (aref trimmed (1- begin))
                                            '(32 9 10 13 ?: ?, ?\[ ?{)))))
                   (and boundary
                        (cl-some (lambda (word) (and (< (length token) (length word))
                                                    (string-prefix-p token word)))
                                 '("true" "false" "null")))))))))

(defun nl-llm-peg--json-number-prefix-p (text)
  "Return non-nil when TEXT is an unfinished or complete numeric prefix."
  (and (> (length text) 0)
       (string-match-p
        "\\`-?\\(?:[0-9]+\\(?:\\.[0-9]*\\)?\\)?\\(?:[eE][+-]?[0-9]*\\)?\\'"
        text)))

(defun nl-llm-peg--repair-json-prefix (text)
  "Return a syntactically complete JSON approximation of partial TEXT."
  (let ((stack nil) (quoted nil) (escaped nil) (quote-start nil)
        (i 0) (trim-end (length text)))
    (while (< i (length text))
      (let ((char (aref text i)))
        (cond (escaped (setq escaped nil))
              ((and quoted (= char ?\\)) (setq escaped t))
              ((= char ?\")
               (if quoted (setq quoted nil)
                 (setq quoted t quote-start i)))
              ((not quoted)
               (cond ((= char ?{) (push ?} stack))
                     ((= char ?\[) (push ?\] stack))
                     ((and stack (= char (car stack))) (pop stack))))))
      (setq i (1+ i)))
    (while (and (> trim-end 0)
                (memq (aref text (1- trim-end)) '(32 9 10 13)))
      (setq trim-end (1- trim-end)))
    (let ((fixed (substring text 0 trim-end)))
      (when (and (eq (car stack) ?}) quote-start
                 (or quoted
                     (and (> (length fixed) quote-start)
                          (= (aref fixed (1- (length fixed))) ?\")))
                 (let ((before (string-trim-right (substring text 0 quote-start))))
                   (and (> (length before) 0)
                        (memq (aref before (1- (length before))) '(?{ ?,)))))
        (setq fixed (concat (if quoted (concat fixed "\"") fixed) ":null")
              quoted nil))
      (when (and (not quoted) (> (length fixed) 0)
                 (= (aref fixed (1- (length fixed))) ?,))
        (setq fixed (if (memq ?\] stack)
                        (concat fixed "null")
                      (substring fixed 0 (1- (length fixed))))))
      (when (and (not quoted) (> (length fixed) 0)
                 (= (aref fixed (1- (length fixed))) ?:))
        (setq fixed (concat fixed "null")))
      (when (and (not quoted) (> (length fixed) 0)
                 (= (aref fixed (1- (length fixed))) ?.))
        (setq fixed (concat fixed "0")))
      (when (and (not quoted)
                 (string-match "[^][{},: \t\n\r]*\\\\'" fixed)
                 (nl-llm-peg--json-number-prefix-p (match-string 0 fixed))
                 (string-match-p "\\\\(?:-\\\\|[eE][+-]?\\\\)\\\\'" (match-string 0 fixed)))
        (setq fixed (concat fixed "0")))
      (when (and (not quoted) (string-match "[[:alpha:]]+\\\\'" fixed))
        (let* ((token (match-string 0 fixed))
               (begin (match-beginning 0))
               (boundary (or (= begin 0)
                             (memq (aref fixed (1- begin))
                                   '(32 9 10 13 ?: ?, ?\[ ?{))))
               (word (cl-find-if (lambda (candidate)
                                   (and (< (length token) (length candidate))
                                        (string-prefix-p token candidate)))
                                 '("true" "false" "null"))))
          (when (and boundary word)
            (setq fixed (concat (substring fixed 0 begin) word)))))
      (concat fixed (if escaped "\"\"" (if quoted "\"" ""))
              (apply #'string stack)))))

(defun nl-llm-peg--json-tree-node (state rule begin end children incomplete)
  "Build one JSON rule node in STATE from BEGIN through END."
  (let* ((base (aref state 1))
         (input-size (aref state 3))
         (text (aref state 0))
         (visible-begin (min begin input-size))
         (visible-end (min end input-size)))
    (list :tag rule :start (+ base visible-begin) :end (+ base visible-end)
          :text (substring text visible-begin visible-end) :children children
          :partial incomplete)))

(defun nl-llm-peg--json-tree-skip-space (state)
  "Advance STATE over JSON whitespace."
  (let ((text (aref state 0)) (size (aref state 5)))
    (while (and (< (aref state 4) size)
                (memq (aref text (aref state 4)) '(32 9 10 13)))
      (aset state 4 (1+ (aref state 4))))))

(defun nl-llm-peg--json-tree-string (state)
  "Read one repaired JSON string using STATE."
  (let* ((text (aref state 0)) (partial (aref state 2))
         (input-size (aref state 3)) (begin (aref state 4))
         (cursor (1+ begin)) (escaped nil) done)
    (while (and (< cursor (aref state 5)) (not done))
      (let ((char (aref text cursor)))
        (cond (escaped (setq escaped nil))
              ((= char ?\\) (setq escaped t))
              ((= char ?\") (setq done t))))
      (setq cursor (1+ cursor)))
    (aset state 4 cursor)
    (nl-llm-peg--json-tree-node state "json-string" begin cursor nil
                                (and partial (> cursor input-size)))))

(defun nl-llm-peg--json-tree-value (state)
  "Read one repaired JSON value using STATE."
  (nl-llm-peg--json-tree-skip-space state)
  (let* ((text (aref state 0)) (size (aref state 5))
         (input-size (aref state 3)) (partial (aref state 2))
         (begin (aref state 4)) (char (and (< begin size) (aref text begin)))
         child)
    (cond
     ((eq char ?{)
      (aset state 4 (1+ begin))
      (nl-llm-peg--json-tree-skip-space state)
      (let (members closed)
        (while (and (< (aref state 4) size)
                    (not (eq (aref text (aref state 4)) ?})))
          (let ((key (nl-llm-peg--json-tree-string state)))
            (nl-llm-peg--json-tree-skip-space state)
            (let* ((cursor (aref state 4))
                   (real-colon (and (< cursor input-size) (< cursor size)
                                    (eq (aref text cursor) ?:))))
              (push key members)
              (when (and (< cursor size) (eq (aref text cursor) ?:))
                (aset state 4 (1+ cursor)))
              (if real-colon
                  (push (nl-llm-peg--json-tree-value state) members)
                (aset state 4 size))))
          (nl-llm-peg--json-tree-skip-space state)
          (when (and (< (aref state 4) size)
                     (eq (aref text (aref state 4)) ?,))
            (aset state 4 (1+ (aref state 4)))
            (nl-llm-peg--json-tree-skip-space state)))
        (when (and (< (aref state 4) size)
                   (eq (aref text (aref state 4)) ?}))
          (aset state 4 (1+ (aref state 4)))
          (setq closed t))
        (setq child
              (nl-llm-peg--json-tree-node
               state "json-object" begin (aref state 4) (nreverse members)
               (and partial (or (not closed) (> (aref state 4) input-size)))))))
     ((eq char ?\[)
      (aset state 4 (1+ begin))
      (nl-llm-peg--json-tree-skip-space state)
      (let (elements closed)
        (while (and (< (aref state 4) size)
                    (not (eq (aref text (aref state 4)) ?\])))
          (push (nl-llm-peg--json-tree-value state) elements)
          (nl-llm-peg--json-tree-skip-space state)
          (when (and (< (aref state 4) size)
                     (eq (aref text (aref state 4)) ?,))
            (aset state 4 (1+ (aref state 4)))
            (nl-llm-peg--json-tree-skip-space state)))
        (when (and (< (aref state 4) size)
                   (eq (aref text (aref state 4)) ?\]))
          (aset state 4 (1+ (aref state 4)))
          (setq closed t))
        (setq child
              (nl-llm-peg--json-tree-node
               state "json-array" begin (aref state 4) (nreverse elements)
               (and partial (or (not closed) (> (aref state 4) input-size)))))))
     ((eq char ?\")
      (setq child (nl-llm-peg--json-tree-string state)))
     (t
      (while (and (< (aref state 4) size)
                  (not (memq (aref text (aref state 4)) '(32 9 10 13 ?, ?} ?\]))))
        (aset state 4 (1+ (aref state 4))))
      (let* ((word (substring text begin (aref state 4)))
             (rule (cond ((and partial (>= begin input-size)) "json-object")
                         ((member word '("true" "false")) "json-bool")
                         ((equal word "null") "json-null")
                         ((and partial
                               (cl-some (lambda (literal)
                                          (and (> (length word) 0)
                                               (< (length word) (length literal))
                                               (string-prefix-p word literal)))
                                        '("true" "false"))) "json-bool")
                         ((and partial (> (length word) 0) (< (length word) 4)
                               (string-prefix-p word "null")) "json-null")
                         (t "json-number")))
             (incomplete
              (and partial
                   (or (>= begin input-size)
                       (and (member rule '("json-bool" "json-null"))
                            (or (and (equal rule "json-bool")
                                     (cl-some (lambda (literal)
                                                (and (< (length word) (length literal))
                                                     (string-prefix-p word literal)))
                                              '("true" "false")))
                                (and (equal rule "json-null")
                                     (< (length word) (length "null")))))
                       (and (equal rule "json-number")
                            (>= (aref state 4) input-size)))))
             (end (aref state 4)))
        (setq child (nl-llm-peg--json-tree-node state rule begin end nil incomplete)))))
    (nl-llm-peg--json-tree-node state "json-value" begin (aref state 4)
                                (list child) (plist-get child :partial))))

(defun nl-llm-peg--json-rule-tree (text start partial input-size)
  "Return JSON rule nodes for repaired TEXT, offset by START."
  (let ((state (vector text start partial input-size 0 (length text))))
    (nl-llm-peg--json-tree-value state)))

(defun nl-llm-peg--json-trailing-object-key (node end)
  "Add b13726's empty partial object key at END in NODE when present."
  (let ((found nil))
    (cl-labels ((walk (current)
                  (let ((children
                         (mapcar (lambda (child)
                                   (if found child (walk child)))
                                 (plist-get current :children))))
                    (setq current (plist-put current :children children))
                    (when (and (not found)
                               (equal (plist-get current :tag) "json-object")
                               (> (length (plist-get current :text)) 0)
                               (eq (aref (plist-get current :text) 0) ?{)
                               (= (plist-get current :end) end))
                      (setq found t)
                      (setq current (plist-put current :partial t))
                      (setq current
                            (plist-put current :children
                                       (append children
                                               (list (list :tag "json-string"
                                                           :start end :end end
                                                           :text "" :children nil
                                                           :partial t))))))
                    current)))
      (walk node))))

(defun nl-llm-peg--parse-json (text pos partial)
  "Match one complete JSON value in TEXT at POS."
  (let* ((length (length text))
         (first (and (< pos length) (aref text pos)))
         (end (cond ((null first) nil)
                    ((memq first '(?{ ?\[)) (nl-llm-peg--json-end text pos))
                    ((= first ?\")
                     (let ((r (nl-llm-peg--run (nl-llm-peg-quoted-string)
                                               text pos partial 0)))
                       (and (eq (plist-get r :status) 'success) (plist-get r :end))))
                    (t (when (string-match "\\`\\(?:true\\|false\\|null\\|-?[0-9]+\\(?:\\.[0-9]+\\)?\\(?:[eE][+-]?[0-9]+\\)?\\)"
                                           (substring text pos))
                         (+ pos (match-end 0)))))))
    (let* ((candidate-status (cond
                    ((and end partial
                          (nl-llm-peg--json-number-prefix-p (substring text pos))) 'need-more)
                    (end 'success)
                    ((and partial
                          (or (= pos length) (nl-llm-peg--json-prefix-valid-p text pos)))
                     'need-more)
                    (t 'fail)))
           (candidate-finish
            (if (eq candidate-status 'success) end
              (if (eq candidate-status 'need-more)
                  (let ((slash-count 0) (cursor length))
                    (while (and (> cursor pos) (= (aref text (1- cursor)) ?\\))
                      (setq slash-count (1+ slash-count)
                            cursor (1- cursor)))
                    (if (= (% slash-count 2) 1) (1- length) length))
                pos)))
           (raw (substring text pos candidate-finish))
           (repaired (and (memq candidate-status '(success need-more))
                          (if (eq candidate-status 'success) raw
                            (nl-llm-peg--repair-json-prefix raw))))
           (decoded (and repaired
                         (condition-case nil
                             (list (json-parse-string
                                    repaired :object-type 'plist :array-type 'list
                                    :null-object nil :false-object :false))
                           (error nil))))
           (status (if (and (memq candidate-status '(success need-more))
                            (null decoded)
                            (not (and (eq candidate-status 'need-more)
                                      (or (= pos length)
                                          (nl-llm-peg--json-prefix-valid-p text pos)))))
                       'fail candidate-status))
           (finish (if (eq status 'fail) pos candidate-finish))
           (value (car decoded))
           (node (and (memq status '(success need-more))
                      (let ((root (nl-llm-peg--json-rule-tree
                                   repaired pos (eq status 'need-more) (length raw))))
                        (when (and (eq status 'need-more)
                                   (string-match-p ",[ \t\n\r]*\\'" raw))
                          (setq root
                                (nl-llm-peg--json-trailing-object-key
                                 root (+ pos (length raw)))))
                        (plist-put root :value value)))))
      (nl-llm-peg--result status pos finish (and node (list node))
                          (eq status 'need-more)))))

(provide 'nl-llm-peg)
;;; nl-llm-peg.el ends here

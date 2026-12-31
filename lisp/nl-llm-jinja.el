;;; nl-llm-jinja.el --- Jinja templates for NeLisp LLM -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Commentary:

;; A compact Jinja compiler and renderer used by the chat layer.

;;; Code:

(require 'cl-lib)

(defconst nl-llm-jinja--missing (make-symbol "nl-llm-jinja-missing"))
(defconst nl-llm-jinja--not-handled (make-symbol "nl-llm-jinja-not-handled"))
(defconst nl-llm-jinja--builtin-function-names
  '("dict" "namespace" "raise_exception" "range" "strftime_now" "tojson"
    "test_is_boolean" "test_is_callable" "test_is_odd" "test_is_even"
    "test_is_false" "test_is_true" "test_is_divisibleby" "test_is_string"
    "test_is_integer" "test_is_float" "test_is_number" "test_is_iterable"
    "test_is_sequence" "test_is_mapping" "test_is_lower" "test_is_upper"
    "test_is_none" "test_is_defined" "test_is_undefined" "test_is_eq"
    "test_is_equalto" "test_is_ge" "test_is_gt" "test_is_greaterthan"
    "test_is_lt" "test_is_lessthan" "test_is_ne" "test_is_in"
    "test_is_test" "test_is_sameas" "test_is_escaped" "test_is_filter")
  "Names registered in llama.cpp b13726's global Jinja function table.")
(defconst nl-llm-jinja--object-method-names
  '("get" "keys" "list" "values" "items" "tojson" "string"
    "length" "dictsort" "join")
  "Names of built-in methods on b13726 Jinja objects.")
(defvar nl-llm-jinja--loop-control nil)
(defvar nl-llm-jinja--loop-depth 0)
(defvar nl-llm-jinja--macro-depth 0)
(defvar nl-llm-jinja--expression-at-eof nil)
(defvar nl-llm-jinja--tuple-identities nil)
(defvar nl-llm-jinja--empty-array-identities nil)
(defvar nl-llm-jinja--namespace-objects nil)
(defvar nl-llm-jinja--undefined-hint nil)
(defvar nl-llm-jinja--render-time nil)
(defvar nl-llm-jinja--test-function-name nil)
(defconst nl-llm-jinja--empty-tuple (make-symbol "nl-llm-jinja-empty-tuple"))

(defun nl-llm-jinja--builtin-function-p (name)
  "Return non-nil when NAME is a b13726 global Jinja function."
  (member name nl-llm-jinja--builtin-function-names))

(defun nl-llm-jinja--test-function-p (name)
  "Return non-nil when NAME is a registered b13726 test function."
  (and (stringp name) (string-prefix-p "test_is_" name)
       (nl-llm-jinja--builtin-function-p name)))

(defun nl-llm-jinja--builtin-function-value-p (value)
  "Return non-nil when VALUE represents a first-class Jinja builtin."
  (and (consp value) (eq (car value) 'nl-llm-jinja-builtin-function)))

(defun nl-llm-jinja--test-in (needle haystack)
  "Apply b13726's `in' test to NEEDLE and HAYSTACK."
  (cond
   ((eq haystack nl-llm-jinja--missing) :false)
   ((nl-llm-jinja--array-like-p haystack)
    (if (cl-some (lambda (item)
                   (nl-llm-jinja--value-equal-p needle item))
                 (nl-llm-jinja--array-values haystack))
        t :false))
   ((stringp haystack)
    (unless (stringp needle)
      (signal 'error
              (list
               (format "'in' test expects args[1] as string when args[0] is string, got args[1] as %s"
                       (nl-llm-jinja--value-type-name needle)))))
    (let ((needle-bytes (encode-coding-string needle 'utf-8-unix t))
          (haystack-bytes (encode-coding-string haystack 'utf-8-unix t)))
      (if (string-match-p (regexp-quote needle-bytes) haystack-bytes)
          t :false)))
   ((hash-table-p haystack)
    (if (nl-llm-jinja--object-has-key-p haystack needle) t :false))
   ((and (consp haystack) (consp (car haystack)))
    (if (cl-some (lambda (pair)
                   (nl-llm-jinja--key-equal-p needle (car pair)))
                 haystack)
        t :false))
   (t (signal 'error
              (list
               (format "'in' test expects iterable as first argument, got %s"
                       (nl-llm-jinja--value-type-name haystack)))))))

(defun nl-llm-jinja--make-empty-array ()
  "Return a uniquely identifiable empty Jinja array."
  (let ((array (make-symbol "nl-llm-jinja-empty-array")))
    (when nl-llm-jinja--empty-array-identities
      (puthash array t nl-llm-jinja--empty-array-identities))
    array))

(defun nl-llm-jinja--empty-array-p (value)
  "Return non-nil when VALUE is a uniquely represented empty Jinja array."
  (and nl-llm-jinja--empty-array-identities
       (symbolp value)
       (gethash value nl-llm-jinja--empty-array-identities)))

(defun nl-llm-jinja--array-like-p (value)
  "Return non-nil when VALUE is an array or a tuple sequence."
  (or (eq value nl-llm-jinja--empty-tuple)
      (nl-llm-jinja--empty-array-p value)
      (and (vectorp value) (not (stringp value)))))

(defun nl-llm-jinja--array-values (value)
  "Return VALUE's sequence items as a list, including empty tuples."
  (cond ((or (eq value nl-llm-jinja--empty-tuple)
             (nl-llm-jinja--empty-array-p value)) nil)
        ((and (vectorp value) (not (stringp value))) (append value nil))
        ((and (listp value) (not (stringp value))) value)
        (t nil)))

(defun nl-llm-jinja--tuple-p (value)
  "Return non-nil when VALUE is a tuple created during this render."
  (or (eq value nl-llm-jinja--empty-tuple)
      (and nl-llm-jinja--tuple-identities
           (vectorp value)
           (gethash value nl-llm-jinja--tuple-identities))))

(defun nl-llm-jinja--mark-tuple (value)
  "Mark and return vector VALUE as an immutable Jinja tuple."
  (if (= (length value) 0)
      nl-llm-jinja--empty-tuple
    (when nl-llm-jinja--tuple-identities
      (puthash value t nl-llm-jinja--tuple-identities))
    value))

(defun nl-llm-jinja--find-operator (expression operators &optional direction)
  "Find a top-level operator in EXPRESSION from OPERATORS.
Return the rightmost match when RIGHTMOST is non-nil, otherwise the leftmost."
  (let ((position 0) (length (length expression)) (quote-char nil)
        (depth 0) (found nil))
    (while (< position length)
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond ((eq character ?\\) (setq position (1+ position)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((memq character '(?\( ?\[ ?\{)) (setq depth (1+ depth)))
         ((memq character '(?\) ?\] ?\})) (setq depth (1- depth)))
         ((= depth 0)
          (dolist (operator operators)
            (let* ((op-length (length operator))
                   (end (+ position op-length))
                   (word (string-match-p "\\`[[:alpha:]]+\\'" operator))
                   (before-ok (or (not word) (= position 0)
                                  (memq (aref expression (1- position)) '(32 9 10))))
                   (after-ok (or (not word)
                                 (and (<= end length)
                                      (or (= end length)
                                          (memq (aref expression end)
                                                '(32 9 10)))))))
              (let* ((left (string-trim (substring expression 0 position)))
                     (unary-minus (and (member operator '("-" "+"))
                                       (or (string-empty-p left)
                                           (memq (aref left (1- (length left)))
                                                 '(43 45 42 47 37 126)))))
                     (slash-part (and (equal operator "/")
                                      (or (and (> position 0)
                                               (= (aref expression (1- position)) 47))
                                          (and (< end length)
                                               (= (aref expression end) 47)))))
                     (better (or (null found)
                                 (if (not (eq direction :first))
                                     (> position (cdr found))
                                   (< position (cdr found)))
                                 (and (= position (cdr found))
                                      (> op-length (length (car found)))))))
                (when (and better (not unary-minus) (not slash-part)
                           (not (and (equal operator " in ")
                                     (string-suffix-p
                                      " not" (substring expression 0 position))))
                           (<= end length)
                           before-ok after-ok
                           (equal (substring expression position end) operator))
                  (setq found (cons operator position)))))))
         (t nil)))
      (setq position (1+ position)))
    found))

(defun nl-llm-jinja--find-operators (expression operators)
  "Find all top-level OPERATORS in EXPRESSION, from left to right."
  (let ((offset 0) matches match)
    (while (setq match
                 (nl-llm-jinja--find-operator
                  (substring expression offset) operators :first))
      (push (cons (car match) (+ offset (cdr match))) matches)
      (setq offset (+ offset (cdr match) (length (car match)))))
    (nreverse matches)))

(defun nl-llm-jinja--decode-string-literal (source)
  "Decode Jinja string literal SOURCE contents, including b13726 hex escapes."
  (let ((position 0)
        (source-length (length source))
        parts)
    (while (< position source-length)
      (let ((character (aref source position)))
        (if (/= character ?\\)
            (progn
              (push (char-to-string character) parts)
              (setq position (1+ position)))
          (when (>= (1+ position) source-length)
            (error "lexer: unexpected end of input after escape character"))
          (let ((escape (aref source (1+ position))))
            (cond
             ((= escape ?x)
              (unless (and (< (+ position 3) source-length)
                           (string-match-p
                            "\\`[[:xdigit:]]\\{2\\}\\'"
                            (substring source (+ position 2) (+ position 4))))
                (error "lexer: invalid hexadecimal escape"))
              (push (char-to-string
                     (string-to-number
                      (substring source (+ position 2) (+ position 4)) 16))
                    parts)
              (setq position (+ position 4)))
             ((= escape ?n)
              (push "\n" parts)
              (setq position (+ position 2)))
             ((= escape ?r)
              (push "\r" parts)
              (setq position (+ position 2)))
             ((= escape ?t)
              (push "\t" parts)
              (setq position (+ position 2)))
             ((= escape ?b)
              (push (char-to-string 8) parts)
              (setq position (+ position 2)))
             ((= escape ?f)
              (push (char-to-string 12) parts)
              (setq position (+ position 2)))
             ((= escape ?v)
              (push (char-to-string 11) parts)
              (setq position (+ position 2)))
             ((memq escape '(?\\ ?\' ?\"))
              (push (char-to-string escape) parts)
              (setq position (+ position 2)))
             (t
              (error "lexer: unknown escape character \\%c" escape)))))))
    (apply #'concat (nreverse parts))))

(defun nl-llm-jinja--hex-character-p (character)
  "Return non-nil when CHARACTER is one ASCII hexadecimal digit."
  (or (and (>= character ?0) (<= character ?9))
      (and (>= character ?a) (<= character ?f))
      (and (>= character ?A) (<= character ?F))))

(defun nl-llm-jinja--skip-string-escape (template position length)
  "Validate the escape at TEMPLATE POSITION and return its last byte index."
  (let ((escape-position (1+ position)))
    (unless (< escape-position length)
      (error "lexer: unexpected end of input after escape character"))
    (let ((escape (aref template escape-position)))
      (cond
       ((= escape ?x)
        (when (>= (+ position 3) length)
          (error "lexer: incomplete hexadecimal escape"))
        (unless (and (nl-llm-jinja--hex-character-p
                      (aref template (+ position 2)))
                     (nl-llm-jinja--hex-character-p
                      (aref template (+ position 3))))
          (error "lexer: invalid hexadecimal escape"))
        (+ position 3))
       ((memq escape '(?n ?t ?r ?b ?f ?v 92 39 34))
        escape-position)
       (t
        (error "lexer: unknown escape character \\%c" escape))))))

(defun nl-llm-jinja--fully-parenthesized-p (expression)
  "Return non-nil when one outer pair encloses EXPRESSION entirely."
  (when (and (> (length expression) 1)
             (= (aref expression 0) 40)
             (= (aref expression (1- (length expression))) 41))
    (let ((position 0) (depth 0) (quote-char nil) (valid t))
      (while (and valid (< position (length expression)))
        (let ((character (aref expression position)))
          (cond
           (quote-char
            (cond ((= character 92) (setq position (1+ position)))
                  ((= character quote-char) (setq quote-char nil))))
           ((memq character '(39 34)) (setq quote-char character))
           ((= character 40) (setq depth (1+ depth)))
           ((= character 41)
            (setq depth (1- depth))
            (when (and (= depth 0) (< position (1- (length expression))))
              (setq valid nil)))))
        (setq position (1+ position)))
      (and valid (= depth 0)))))

(defun nl-llm-jinja--split-top-level-pipes (expression)
  "Split EXPRESSION on unquoted top-level Jinja filter pipes."
  (let ((position 0)
        (start 0)
        (source-length (length expression))
        (quote-char nil)
        (depth 0)
        parts)
    (while (< position source-length)
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond ((= character 92) (setq position (1+ position)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((memq character '(40 91 123)) (setq depth (1+ depth)))
         ((memq character '(41 93 125)) (setq depth (1- depth)))
         ((and (= depth 0) (= character 124))
          (push (string-trim (substring expression start position)) parts)
          (setq start (1+ position)))))
      (setq position (1+ position)))
    (push (string-trim (substring expression start)) parts)
    (nreverse parts)))

(defun nl-llm-jinja--trailing-index-parts (expression)
  "Return (OBJECT . INDEX) when EXPRESSION ends in a computed index."
  (let ((position 0) (length (length expression)) (depth 0)
        (quote-char nil) (last-open nil))
    (while (< position length)
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond ((= character 92) (setq position (1+ position)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((= character 91)
          (when (= depth 0) (setq last-open position))
          (setq depth (1+ depth)))
         ((= character 93) (setq depth (1- depth)))))
      (setq position (1+ position)))
    (when (and last-open (= depth 0) (= (aref expression (1- length)) 93)
               (> last-open 0))
      (cons (string-trim (substring expression 0 last-open))
            (string-trim (substring expression (1+ last-open) (1- length)))))))

(defun nl-llm-jinja--trailing-slice-parts (expression)
  "Return (OBJECT . FIELDS) for a slice with nested index expressions."
  (let ((position 0) (length (length expression)) (square-depth 0)
        (round-depth 0) (brace-depth 0) (quote-char nil) (last-open nil)
        (colons nil))
    (while (< position length)
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond ((= character 92) (setq position (1+ position)))
                ((= character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((= character 91)
          (when (= square-depth 0) (setq last-open position))
          (setq square-depth (1+ square-depth)))
         ((= character 93) (setq square-depth (1- square-depth)))
         ((= character 40) (setq round-depth (1+ round-depth)))
         ((= character 41) (setq round-depth (1- round-depth)))
         ((= character 123) (setq brace-depth (1+ brace-depth)))
         ((= character 125) (setq brace-depth (1- brace-depth)))
         ((and (= character 58) (= square-depth 1)
               (= round-depth 0) (= brace-depth 0))
          (push position colons))))
      (setq position (1+ position)))
    (when (and last-open (= square-depth 0)
               (= (aref expression (1- length)) 93) colons)
      (let* ((start (1+ last-open))
             (end (1- length))
             (cuts (nreverse colons))
             (cursor start)
             (fields nil))
        (dolist (cut cuts)
          (push (string-trim (substring expression cursor cut)) fields)
          (setq cursor (1+ cut)))
        (push (string-trim (substring expression cursor end)) fields)
        (cons (string-trim (substring expression 0 last-open))
              (nreverse fields))))))

(defun nl-llm-jinja--trailing-member-parts (expression)
  "Return (OBJECT . MEMBER) for a member after a computed index."
  (let ((position (nl-llm-jinja--find-operator expression '("."))))
    (when position
      (let ((object (string-trim (substring expression 0 (cdr position))))
            (member (string-trim (substring expression
                                             (1+ (cdr position))))))
        (when (and (or (string-match-p "\\[" object)
                       (string-suffix-p ")" object)
                       (string-suffix-p "}" object))
                   (string-match-p "\\`[[:alpha:]_][[:alnum:]_]*\\'" member))
          (cons object member))))))

(defun nl-llm-jinja--method-call-parts (expression)
  "Return (OBJECT METHOD ARGUMENTS) for a top-level method call."
  (let ((position (nl-llm-jinja--find-operator expression '("."))))
    (when position
      (let ((object (string-trim (substring expression 0 (cdr position))))
            (suffix (string-trim (substring expression (1+ (cdr position))))))
        (when (string-match
               "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*(\\(\\(?:.\\|\n\\)*\\))\\'"
               suffix)
          (list object (match-string 1 suffix) (match-string 2 suffix)))))))

(defun nl-llm-jinja--trailing-call-parts (expression)
  "Return (CALLEE . ARGUMENTS) for a computed call at the end of EXPRESSION."
  (let ((position 0) (length (length expression))
        (round-depth 0) (square-depth 0) (brace-depth 0)
        (quote-char nil) (last-open nil))
    (while (< position length)
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond ((eq character ?\\) (setq position (1+ position)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(?\' ?\")) (setq quote-char character))
         ((= character ?\[) (setq square-depth (1+ square-depth)))
         ((= character ?\]) (setq square-depth (1- square-depth)))
         ((= character ?{) (setq brace-depth (1+ brace-depth)))
         ((= character ?}) (setq brace-depth (1- brace-depth)))
         ((= character ?\()
          (when (and (= round-depth 0) (= square-depth 0) (= brace-depth 0))
            (setq last-open position))
          (setq round-depth (1+ round-depth)))
         ((= character ?\)) (setq round-depth (1- round-depth)))))
      (setq position (1+ position)))
    (when (and last-open (= round-depth 0) (= square-depth 0)
               (= brace-depth 0) (> last-open 0)
               (= (aref expression (1- length)) ?\)))
      (cons (string-trim (substring expression 0 last-open))
            (string-trim (substring expression (1+ last-open) (1- length)))))))

(defun nl-llm-jinja--unclosed-parenthesis-p (expression)
  "Return non-nil when EXPRESSION has an unclosed parenthesis outside strings."
  (let ((position 0) (depth 0) (quote-char nil) (escaped nil))
    (while (< position (length expression))
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((eq character ?\() (setq depth (1+ depth)))
         ((and (eq character ?\)) (> depth 0))
          (setq depth (1- depth)))))
      (setq position (1+ position)))
    (> depth 0)))

(defun nl-llm-jinja--unclosed-list-p (expression)
  "Return non-nil when EXPRESSION has an unclosed list bracket."
  (let ((position 0) (depth 0) (quote-char nil) (escaped nil))
    (while (< position (length expression))
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((eq character ?\[) (setq depth (1+ depth)))
         ((and (eq character ?\]) (> depth 0))
          (setq depth (1- depth)))))
      (setq position (1+ position)))
    (> depth 0)))

(defun nl-llm-jinja--unclosed-string-p (expression)
  "Return non-nil when EXPRESSION ends inside a quoted string."
  (let ((position 0) (quote-char nil) (escaped nil))
    (while (< position (length expression))
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character)))
        (setq position (1+ position))))
    (and quote-char (not escaped))))

(defun nl-llm-jinja--unclosed-mapping-p (expression)
  "Return non-nil when EXPRESSION has an unclosed mapping brace."
  (let ((position 0) (depth 0) (quote-char nil) (escaped nil))
    (while (< position (length expression))
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((eq character ?{) (setq depth (1+ depth)))
         ((and (eq character ?}) (> depth 0))
          (setq depth (1- depth)))))
      (setq position (1+ position)))
    (> depth 0)))

(defun nl-llm-jinja--adjacent-atom (expression)
  "Return the second token in the two adjacent atoms in EXPRESSION."
  (when (string-match
         "\\`\\([[:alpha:]_][[:alnum:]_]*\\|[0-9]+\\)[[:space:]]+\\([[:alpha:]_][[:alnum:]_]*\\|[0-9]+\\)\\'"
         expression)
    (match-string 2 expression)))

(defun nl-llm-jinja--unexpected-operator (expression)
  "Return an unsupported top-level operator token in EXPRESSION, if any."
  (let ((position 0) (length (length expression)) (depth 0)
        (quote-char nil) (escaped nil) unexpected)
    (while (and (< position length) (not unexpected))
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character quote-char) (setq quote-char nil)))
          (setq position (1+ position)))
         ((memq character '(39 34))
          (setq quote-char character position (1+ position)))
         ((memq character '(40 91 123))
          (setq depth (1+ depth) position (1+ position)))
         ((memq character '(41 93 125))
          (setq depth (max 0 (1- depth)) position (1+ position)))
         ((and (= depth 0)
               (memq character '(33 37 38 42 43 45 47 60 61 62 94 126)))
          (let ((start position))
            (while (and (< position length)
                        (memq (aref expression position)
                              '(33 37 38 42 43 45 47 60 61 62 94 126)))
              (setq position (1+ position)))
            (let ((operator (substring expression start position)))
              (unless (member operator '("+" "-" "*" "/" "//" "%" "~"
                                         "==" "!=" ">" "<" ">=" "<="))
                (setq unexpected operator)))))
         (t (setq position (1+ position))))))
    unexpected))

(defun nl-llm-jinja--parse-expression (expression)
  "Compile one Jinja EXPRESSION into a small expression tree."
  (catch 'nl-llm-jinja--comparison-chain
    (let ((expression (string-trim expression))
        (groups '(("or") ("and") ("==" "!=" ">=" "<=" ">" "<"
                   " not in " " in ")
                  ("~") ("+" "-") ("*" "//" "/" "%")))
        (match (nl-llm-jinja--find-operator expression '(" if ") :first)))
    (when (and (not nl-llm-jinja--expression-at-eof)
               (nl-llm-jinja--unclosed-parenthesis-p expression))
      (error "parser: Parser Error: Expected ) (Got }})"))
    (when (and (not nl-llm-jinja--expression-at-eof)
               (nl-llm-jinja--unclosed-list-p expression))
      (error "Unexpected token: }} of type 11"))
    (when (and (not nl-llm-jinja--expression-at-eof)
               (nl-llm-jinja--unclosed-mapping-p expression))
      (error "parser: Parser Error: Expected }} (Got })"))
    (let ((operator (nl-llm-jinja--unexpected-operator expression)))
      (when operator
        (error "parser: Parser Error: Expected }} (Got %s)" operator)))
    (when (string-empty-p expression)
      (error (if nl-llm-jinja--expression-at-eof
                 "parser: Parser Error: Unexpected EOF"
               "Unexpected token: }} of type 11")))
    (when (equal expression "not")
      (error (if nl-llm-jinja--expression-at-eof
                 "parser: Parser Error: Unexpected EOF"
               "Unexpected token: }} of type 11")))
    (when (and (not (nl-llm-jinja--find-operator expression '(" and " " or ")))
               (string-match
                "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+not[[:space:]]+in[[:space:]]+\\(.+\\)\\'"
                expression))
      (setq expression (concat (match-string 1 expression) " not in "
                               (match-string 2 expression))))
    (when (string-match "\\`not(\\(.*\\))\\'" expression)
      (setq expression (concat "not (" (match-string 1 expression) ")")))
    (when (string-match
           "\\`not[[:space:]]+\\(.+?\\)[[:space:]]+is[[:space:]]+\\(callable\\|escaped\\|filter\\|test\\|defined\\|undefined\\|none\\|number\\|integer\\|float\\|boolean\\|string\\|mapping\\|sequence\\|iterable\\|true\\|false\\|odd\\|even\\|lower\\|upper\\)\\'"
           expression)
      (setq expression (concat "not (" (match-string 1 expression)
                               " is " (match-string 2 expression) ")")))
    (let ((negative-test
           (when (and (not (nl-llm-jinja--find-operator
                            expression '(" and " " or ")))
                      (string-match
                  "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+not[[:space:]]+\\(callable\\|escaped\\|filter\\|test\\|defined\\|undefined\\|none\\|number\\|integer\\|float\\|boolean\\|string\\|mapping\\|sequence\\|iterable\\|true\\|false\\|odd\\|even\\|lower\\|upper\\)\\'"
                       expression))
             (cons (match-string 1 expression) (match-string 2 expression)))))
      (when negative-test
        (setq expression
              (concat "not (" (car negative-test)
                      " is " (cdr negative-test) ")"))))
    (when (and (not (equal expression "()"))
               (nl-llm-jinja--fully-parenthesized-p expression))
      (let ((inside (substring expression 1 -1)))
        (unless (> (length (nl-llm-jinja--split-arguments inside)) 1)
          (setq expression inside))))
    (let ((comparison-operators
           (nl-llm-jinja--find-operators
            expression '(" not in " " in " "==" "!=" ">=" "<=" ">" "<"))))
      (when (and (> (length comparison-operators) 1)
                 (not (nl-llm-jinja--find-operator
                       expression '(" and " " or " " if "))))
        (let ((start 0) operands)
          (dolist (comparison comparison-operators)
            (push (nl-llm-jinja--parse-expression
                   (substring expression start (cdr comparison))) operands)
            (setq start (+ (cdr comparison) (length (car comparison)))))
          (push (nl-llm-jinja--parse-expression (substring expression start))
                operands)
          (throw 'nl-llm-jinja--comparison-chain
                 (list 'comparison-chain (nreverse operands)
                       (mapcar (lambda (comparison)
                                 (string-trim (car comparison)))
                               comparison-operators)))))
    (unless match
      (setq match (nl-llm-jinja--find-operator expression '(" if ") :first)))
    (dolist (operators groups)
      (unless match
        (setq match (nl-llm-jinja--find-operator expression operators))))
    (let ()
      (if match
          (let* ((operator (car match))
                 (position (cdr match))
                 (left (string-trim (substring expression 0 position)))
                 (right (string-trim (substring expression
                                                (+ position (length operator))))))
            (if (equal operator " if ")
                (let* ((else-match
                        (nl-llm-jinja--find-operator right '(" else ") :first)))
                  (if else-match
                      (list 'conditional
                            (nl-llm-jinja--parse-expression
                             (substring right 0 (cdr else-match)))
                            (nl-llm-jinja--parse-expression left)
                            (nl-llm-jinja--parse-expression
                             (substring right (+ (cdr else-match)
                                                 (length (car else-match))))))
                    (list 'select (nl-llm-jinja--parse-expression left)
                          (nl-llm-jinja--parse-expression right))))
              (list 'binary (string-trim operator)
                    (nl-llm-jinja--parse-expression left)
                    (nl-llm-jinja--parse-expression right))))
        (if (string-match
             "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+not[[:space:]]+\\(divisibleby\\|equalto\\|sameas\\|eq\\|ne\\|ge\\|gt\\|greaterthan\\|lt\\|lessthan\\)[[:space:]]+\\(.+\\)\\'"
             expression)
            (let ((test-name (match-string 2 expression))
                  (left (match-string 1 expression))
                  (argument (match-string 3 expression)))
              (list 'not
                    (list 'test test-name
                          (nl-llm-jinja--parse-expression left)
                          (nl-llm-jinja--parse-expression argument))))
          (if (string-match
             "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+not[[:space:]]+\\(divisibleby\\|equalto\\|sameas\\|eq\\|ne\\|ge\\|gt\\|greaterthan\\|lt\\|lessthan\\)(\\(.+\\))\\'"
             expression)
            (let ((test-name (match-string 2 expression))
                  (left (match-string 1 expression))
                  (argument (match-string 3 expression)))
              (list 'not
                    (list 'test test-name
                          (nl-llm-jinja--parse-expression left)
                          (nl-llm-jinja--parse-expression argument))))
          (if (string-match
             "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+\\(divisibleby\\|equalto\\|sameas\\|eq\\|ne\\|ge\\|gt\\|greaterthan\\|lt\\|lessthan\\)(\\(.+\\))\\'"
             expression)
            (let ((test-name (match-string 2 expression))
                  (left (match-string 1 expression))
                  (argument (match-string 3 expression)))
              (list 'test test-name
                    (nl-llm-jinja--parse-expression left)
                    (nl-llm-jinja--parse-expression argument)))
          (if (string-match
               "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+\\(divisibleby\\|equalto\\|sameas\\|eq\\|ne\\|ge\\|gt\\|greaterthan\\|lt\\|lessthan\\)[[:space:]]+\\(.+\\)\\'"
               expression)
              (let ((test-name (match-string 2 expression))
                    (left (match-string 1 expression))
                    (argument (match-string 3 expression)))
                (list 'test test-name
                      (nl-llm-jinja--parse-expression left)
                      (nl-llm-jinja--parse-expression argument)))
          (if (string-match
             "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+\\(callable\\|escaped\\|filter\\|test\\|defined\\|undefined\\|none\\|number\\|integer\\|float\\|boolean\\|string\\|mapping\\|sequence\\|iterable\\|true\\|false\\|odd\\|even\\|lower\\|upper\\)\\'"
             expression)
            (list 'test (match-string 2 expression)
                  (nl-llm-jinja--parse-expression (match-string 1 expression)))
          (if (string-prefix-p "not " expression)
            (list 'not (nl-llm-jinja--parse-expression (substring expression 4)))
          (let* ((parts (nl-llm-jinja--split-top-level-pipes expression))
                 (base (string-trim (car parts)))
                 (literal
                  (cond ((member base '("true" "True")) (cons t t))
                        ((member base '("false" "False")) (cons t :false))
                        ((member base '("none" "None")) (cons t nil))
                        ((string-match-p "\\`-?[0-9]+\\(?:\\.[0-9]+\\)?\\'" base)
                         (cons t (string-to-number base)))
                        ((and (> (length base) 1)
                              (memq (aref base 0) '(39 34))
                              (eq (aref base 0) (aref base (1- (length base)))))
                         (cons t (nl-llm-jinja--decode-string-literal (substring base 1 -1))))))
                 (node
                  (cond
                   ((and (> (length base) 1)
                         (memq (aref base 0) '(?- ?+)))
                    (list 'unary (char-to-string (aref base 0))
                          (nl-llm-jinja--parse-expression (substring base 1))))
                   ((nl-llm-jinja--fully-parenthesized-p base)
                    (let* ((inside (substring base 1 -1))
                           (parts (nl-llm-jinja--split-arguments inside)))
                      (if (or (null parts) (> (length parts) 1)
                              (string-match-p ",\\s-*\\'" inside))
                          (cons 'tuple
                                (mapcar #'nl-llm-jinja--parse-expression parts))
                        (nl-llm-jinja--parse-expression (car parts)))))
                   ((string-match "\\`range[[:space:]]*(\\(\\(?:.\\|\n\\)*\\))\\'" base)
                    (let ((arguments (match-string 1 base)))
                      (list 'call "range"
                            (unless (string-empty-p (string-trim arguments))
                              (mapcar #'nl-llm-jinja--parse-argument
                                      (nl-llm-jinja--split-arguments
                                       arguments))))))
                   ((nl-llm-jinja--method-call-parts base)
                    (let ((parts (nl-llm-jinja--method-call-parts base)))
                      (list 'method
                            (nl-llm-jinja--parse-expression (car parts))
                            (cadr parts)
                            (unless (string-empty-p (string-trim (nth 2 parts)))
                              (mapcar #'nl-llm-jinja--parse-argument
                                      (nl-llm-jinja--split-arguments
                                       (nth 2 parts)))))))
                   ((string-match
                     "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*(\\(\\(?:.\\|\n\\)*\\))\\'"
                     base)
                    (let ((name (match-string 1 base))
                          (arguments (match-string 2 base)))
                      (let ((parsed-arguments
                             (unless (string-empty-p (string-trim arguments))
                               (mapcar #'nl-llm-jinja--parse-argument
                                       (nl-llm-jinja--split-arguments
                                        arguments)))))
                        (if (member name '("true" "True" "false" "False"
                                           "none" "None"))
                            (list 'call-value
                                  (nl-llm-jinja--parse-expression name)
                                  parsed-arguments)
                          (list 'call name parsed-arguments)))))
                   ((nl-llm-jinja--trailing-call-parts base)
                    (let ((parts (nl-llm-jinja--trailing-call-parts base)))
                      (list 'call-value
                            (nl-llm-jinja--parse-expression (car parts))
                            (unless (string-empty-p (cdr parts))
                              (mapcar #'nl-llm-jinja--parse-argument
                                      (nl-llm-jinja--split-arguments
                                       (cdr parts)))))))
                   ((nl-llm-jinja--trailing-member-parts base)
                    (let ((parts (nl-llm-jinja--trailing-member-parts base)))
                      (list 'member
                            (nl-llm-jinja--parse-expression (car parts))
                            (cdr parts))))
                   ((nl-llm-jinja--trailing-slice-parts base)
                    (let* ((parts (nl-llm-jinja--trailing-slice-parts base))
                           (fields (cdr parts)))
                      (when (> (length fields) 3)
                        (error "Jinja slice expects at most three fields"))
                      (list 'slice (nl-llm-jinja--parse-expression (car parts))
                            (mapcar (lambda (part)
                                      (unless (string-empty-p part)
                                        (nl-llm-jinja--parse-expression part)))
                                    fields))))
                   ((nl-llm-jinja--trailing-index-parts base)
                    (let ((parts (nl-llm-jinja--trailing-index-parts base)))
                      (list 'index
                            (nl-llm-jinja--parse-expression (car parts))
                            (nl-llm-jinja--parse-expression (cdr parts)))))
                   ((and (>= (length base) 2) (eq (aref base 0) ?\[)
                         (eq (aref base (1- (length base))) ?\]))
                    (cons 'list
                          (unless (string-empty-p
                                   (string-trim (substring base 1 -1)))
                            (mapcar #'nl-llm-jinja--parse-expression
                                    (nl-llm-jinja--split-arguments
                                     (substring base 1 -1))))))
                   ((and (>= (length base) 2) (eq (aref base 0) ?{)
                         (eq (aref base (1- (length base))) ?}))
                    (cons 'mapping
                          (unless (string-empty-p
                                   (string-trim (substring base 1 -1)))
                            (mapcar
                             (lambda (part)
                               (let ((colon (nl-llm-jinja--find-operator
                                             part '(":"))))
                                 (unless colon
                                 (error "Unsupported Jinja mapping item: %s" part))
                                 (cons
                                  (nl-llm-jinja--parse-expression
                                   (string-trim
                                    (substring part 0 (cdr colon))))
                                  (nl-llm-jinja--parse-expression
                                   (string-trim
                                    (substring part (1+ (cdr colon))))))))
                             (nl-llm-jinja--split-arguments
                              (substring base 1 -1))))))
                   ((string-match "\\`\\(.+\\)\\[\\([^][]*:[^][]*\\)\\]\\'" base)
                    (let* ((object (match-string 1 base))
                           (parts (split-string (match-string 2 base) ":" nil)))
                      (when (> (length parts) 3)
                        (error "Jinja slice expects at most three fields"))
                      (list 'slice (nl-llm-jinja--parse-expression object)
                            (mapcar (lambda (part)
                                      (unless (string-empty-p part)
                                        (nl-llm-jinja--parse-expression part)))
                                    parts))))
                   ((nl-llm-jinja--adjacent-atom base)
                    (error "parser: Parser Error: Expected }} (Got %s)"
                           (nl-llm-jinja--adjacent-atom base)))
                   (literal (list 'literal (cdr literal)))
                   (t (cons 'var (nl-llm-jinja--parse-path base))))))
            (if (cdr parts)
                (list 'filters node (mapcar #'nl-llm-jinja--parse-filter
                                            (cdr parts)))
              node))))))))))))))

(defun nl-llm-jinja--parse-filter (source)
  "Compile a filter SOURCE with optional simple positional arguments."
  (let ((source (string-trim source)))
        (if (string-match
         "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*(\\(\\(?:.\\|\n\\)*\\))\\'"
         source)
        (let ((name (match-string 1 source))
              (arguments (match-string 2 source)))
          (list name
                (unless (string-empty-p (string-trim arguments))
                  (mapcar #'nl-llm-jinja--parse-argument
                          (nl-llm-jinja--split-arguments arguments)))))
      (list source nil))))

(defun nl-llm-jinja--parse-argument (source)
  "Compile positional, keyword, or unpacked argument SOURCE."
  (cond
   ((string-prefix-p "**" (string-trim-left source))
    (list 'kw-unpack
          (nl-llm-jinja--parse-argument-value
           (substring (string-trim-left source) 2))))
   ((string-prefix-p "*" (string-trim-left source))
    (list 'unpack
          (nl-llm-jinja--parse-argument-value
           (substring (string-trim-left source) 1))))
   ((string-match
     "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*=[[:space:]]*\\(\\(?:.\\|\n\\)+\\)\\'"
     source)
    (list 'kw (match-string 1 source)
          (nl-llm-jinja--parse-argument-value (match-string 2 source))))
   (t (nl-llm-jinja--parse-argument-value source))))

(defun nl-llm-jinja--parse-argument-value (source)
  "Compile an argument SOURCE, including tuple literals."
  (let ((source (string-trim source)))
    (if (nl-llm-jinja--fully-parenthesized-p source)
        (let* ((inside (substring source 1 -1))
               (parts (nl-llm-jinja--split-arguments inside)))
          (if (> (length parts) 1)
              (cons 'tuple (mapcar #'nl-llm-jinja--parse-argument parts))
            (nl-llm-jinja--parse-expression inside)))
      (nl-llm-jinja--parse-expression source))))

(defun nl-llm-jinja--split-arguments (source)
  "Split SOURCE at commas outside strings and nested delimiters."
  (let ((position 0) (start 0) (length (length source))
        (quote-char nil) (depth 0) (parts nil))
    (while (< position length)
      (let ((character (aref source position)))
        (cond
         (quote-char
          (cond ((eq character ?\\) (setq position (1+ position)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((memq character '(?\( ?\[ ?\{)) (setq depth (1+ depth)))
         ((memq character '(?\) ?\] ?\})) (setq depth (1- depth)))
         ((and (= depth 0) (= character ?,))
          (push (string-trim (substring source start position)) parts)
          (setq start (1+ position)))))
      (setq position (1+ position)))
    (let ((tail (string-trim (substring source start))))
      (unless (string-empty-p tail) (push tail parts)))
    (nreverse parts)))

(defalias 'nl-llm-jinja--expression #'nl-llm-jinja--parse-expression)

(defun nl-llm-jinja--statement-expression (source)
  "Parse statement expression SOURCE with statement delimiter diagnostics."
  (condition-case err
      (nl-llm-jinja--expression source)
    (error
     (let ((message (error-message-string err)))
       (cond
        ((equal message "Unexpected token: }} of type 11")
         (error "Unexpected token: %%} of type 9"))
        ((string-match
          "\\`parser: Parser Error: Expected }} (Got \\(.*\\))\\'"
          message)
         (error "parser: Parser Error: Expected %%} (Got %s)"
                (match-string 1 message)))
        (t (signal (car err) (cdr err))))))))

(defun nl-llm-jinja--lex (template)
  "Tokenize TEMPLATE into text, expression, and statement nodes."
  (let ((position 0)
        (length (length template))
        (tokens nil))
    (while (< position length)
      (let* ((expression-open (string-match "{{" template position))
             (statement-open (string-match "{%" template position))
             (comment-open (string-match "{#" template position))
             (open (cond ((null expression-open) statement-open)
                         ((null statement-open) expression-open)
                         ((< expression-open statement-open) expression-open)
                         (t statement-open)))
             (open (cond ((null open) comment-open)
                         ((null comment-open) open)
                         ((< comment-open open) comment-open)
                         (t open))))
        (if (null open)
            (progn
              (push (cons 'text (substring template position)) tokens)
              (setq position length))
          (let* ((comment (eq (aref template (1+ open)) ?#))
                 (statement (eq (aref template (1+ open)) ?%))
                 (delimiter (cond (comment "#}") (statement "%}")
                                  (t "}}")))
                 (trim-left (and (< (+ open 2) length)
                                 (eq (aref template (+ open 2)) ?-)))
                 (content-start (+ open (if trim-left 3 2)))
                 (close-trim (if comment
                                 (string-match "-#}" template content-start)
                               (nl-llm-jinja--find-template-close
                                template content-start (concat "-" delimiter))))
                 (close-normal (if comment
                                   (string-match "#}" template content-start)
                                 (nl-llm-jinja--find-template-close
                                  template content-start delimiter)))
                 (close (cond ((null close-normal) close-trim)
                              ((null close-trim) close-normal)
                              ((< close-trim close-normal) close-trim)
                              (t close-normal)))
                 (trim-right (and close-trim (= close close-trim))))
            (when (> open position)
              (let* ((text (substring template position open))
                     (line-start
                      (1+ (or (cl-position ?\n template :end open :from-end t)
                              -1))))
                (when (and (or statement comment) (not trim-left)
                           (>= line-start position)
                           (string-match-p
                            "\\`[ \t]*\\'"
                            (substring template line-start open)))
                  (setq text (substring text 0 (- line-start position))))
                (push (cons 'text (if trim-left
                                      (string-trim-right text)
                                    text)) tokens)))
            (unless close
              (cond
               (comment
                (error "lexer: missing end of comment tag"))
               (statement
                (error "parser: Parser Error: Expected %%} (Got )"))
               ((string-empty-p
                 (string-trim (substring template content-start)))
                (error "parser: Parser Error: Unexpected EOF"))
               ((and (not statement)
                     (nl-llm-jinja--unclosed-string-p
                      (substring template content-start)))
                (error "lexer: unexpected end of input during consume_while"))
               (t
                ;; The reference parser checks the expression before it asks
                ;; for the closing delimiter.  Let the same expression parser
                ;; reject malformed content, then report its missing closer.
                (let ((nl-llm-jinja--expression-at-eof t))
                  (nl-llm-jinja--expression
                   (string-trim (substring template content-start))))
                (error "parser: Parser Error: Expected }} (Got )"))))
            (unless comment
              (let ((content (string-trim
                              (substring template content-start close))))
                (when (and (not statement) (string-empty-p content))
                  (error "parser: Parser Error: Expected expression (Got }})"))
                (push (if statement (cons 'stmt content)
                        (nl-llm-jinja--expression content)) tokens)))
            (setq position (+ close (if trim-right 3 2)))
            (when (and (or statement comment) (not trim-right)
                       (< position length)
                       (= (aref template position) ?\n))
              (setq position (1+ position)))
            (when trim-right
              (while (and (< position length)
                          (memq (aref template position) '(32 9 10 13)))
                (setq position (1+ position))))))))
    (nreverse tokens)))

(defun nl-llm-jinja--tag-name (tag)
  "Return the statement name at the beginning of TAG."
  (if (string-match "\\`[[:alpha:]_]+" tag)
      (match-string 0 tag)
    (car (split-string tag "[[:space:]]+" t))))

(defun nl-llm-jinja--find-template-close (template start delimiter)
  "Find DELIMITER in TEMPLATE from START, skipping quoted occurrences."
  (let ((position start) (length (length template)) (quote-char nil)
        (found nil))
    (while (and (< position length) (not found))
      (let ((character (aref template position)))
        (cond
         (quote-char
          (cond ((= character 92)
                 (setq position
                       (nl-llm-jinja--skip-string-escape
                        template position length)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((and (string-prefix-p "-" delimiter)
               (let ((base (substring delimiter 1)))
                 (and (<= (+ position (length base)) length)
                      (equal (substring template position
                                        (+ position (length base)))
                             base))))
          (setq position length))
         ((and (<= (+ position (length delimiter)) length)
               (equal (substring template position
                                 (+ position (length delimiter)))
                      delimiter))
          (setq found position))))
      (unless found (setq position (1+ position))))
    found))

(defun nl-llm-jinja--parse-if-branches (tokens index)
  "Parse an if or elif branch beginning at TOKENS INDEX."
  (let* ((token (nth index tokens))
         (tag (nl-llm-jinja--tag-name (cdr token)))
         (expression (string-trim (substring (cdr token) (length tag))))
         (body-result (nl-llm-jinja--parse-sequence
                       tokens (1+ index) '("elif" "else" "endif")))
         (next-index (nth 1 body-result))
         (end-tag (nth 2 body-result))
         (else-body nil)
         (advance 1))
    (when (string-empty-p expression)
      (signal 'error (list "Unexpected token: %} of type 9")))
    (cond
     ((equal end-tag "elif")
      (let ((nested (nl-llm-jinja--parse-if-branches tokens next-index)))
        (setq else-body (list (list 'if (car nested) (cadr nested) (nth 2 nested)))
              next-index (nth 3 nested)
              end-tag (nth 4 nested)
              advance 0)))
     ((equal end-tag "else")
      (let* ((else-token (nth next-index tokens))
             (else-header (cdr else-token))
             (extra (and (string-match "\\`else[[:space:]]+\\(.+\\)\\'"
                                       else-header)
                         (match-string 1 else-header)))
             (else-result
             (nl-llm-jinja--parse-sequence
              tokens (1+ next-index) '("endif"))))
        (when extra
          (error "parser: Parser Error: Expected %%} (Got %s)"
                 (car (split-string extra))))
        (setq else-body (car else-result)
              next-index (nth 1 else-result)
              end-tag (nth 2 else-result)))))
    (list (nl-llm-jinja--statement-expression expression) (car body-result)
          else-body (+ next-index advance) end-tag)))

(defun nl-llm-jinja--parse-sequence (tokens index stop-tags)
  "Parse TOKENS from INDEX until one of STOP-TAGS."
  (let ((nodes nil)
        (length (length tokens))
        (done nil))
    (while (and (< index length) (not done))
      (let* ((token (nth index tokens))
             (tag (and (eq (car-safe token) 'stmt) (nl-llm-jinja--tag-name (cdr token)))))
        (if (and tag (member tag stop-tags))
            (setq done tag)
          (cond
           ((not tag)
            (push token nodes)
            (setq index (1+ index)))
           ((equal tag "if")
            (let ((branches (nl-llm-jinja--parse-if-branches tokens index)))
              (unless (equal (nth 4 branches) "endif")
                (error "Unexpected token type"))
              (push (list 'if (car branches) (cadr branches) (nth 2 branches))
                    nodes)
              (setq index (nth 3 branches))))
           ((equal tag "for")
            (let* ((header (cdr token))
                   (in-position
                    (and (string-prefix-p "for " header)
                         (or (nl-llm-jinja--find-operator
                              (substring header 4) '(" in "))
                             (let ((target (substring header 4)))
                               (when (string-match
                                      "\\`\\(.+\\)[[:space:]]+in\\'"
                                      target)
                                 (cons " in"
                                       (length (match-string 1 target)))))))))
              (unless in-position
                (if (string-empty-p (string-trim
                                     (substring header (length "for"))))
                    (error "parser: Parser Error: Expected expression (Got %%})")
                  (signal 'error (list "Expected 'in'"))))
              (let* ((target-source
                      (string-trim
                       (substring header 4 (+ 4 (cdr in-position)))))
                     (source-expression
                      (string-trim
                       (substring header (+ 4 (cdr in-position)
                                            (length (car in-position))))))
                     (target-source
                      (if (and (> (length target-source) 1)
                               (eq (aref target-source 0) ?\()
                               (eq (aref target-source (1- (length target-source))) ?\)))
                          (substring target-source 1 -1)
                        target-source))
                     (targets (mapcar #'string-trim
                                      (split-string target-source "," t)))
                     (name (if (= (length targets) 1) (car targets) targets))
                     (expression source-expression)
                     (filter-position
                      (nl-llm-jinja--find-operator expression '(" if ")))
                     (filter-expression
                      (and filter-position
                           (nl-llm-jinja--statement-expression
                            (substring expression
                                       (+ (cdr filter-position) 4)))))
                     (expression
                      (if filter-position
                          (string-trim (substring expression 0 (cdr filter-position)))
                        expression))
                     (body-result (nl-llm-jinja--parse-sequence
                                   tokens (1+ index) '("else" "endfor")))
                     (body (car body-result))
                     (else-body nil)
                     (end-result body-result))
                (when (and (null filter-position)
                           (string-match-p "[[:space:]]if\\'" expression))
                  (error "Unexpected token: %%} of type 9"))
                (when (string-empty-p expression)
                  (error "Unexpected token: %%} of type 9"))
                (unless (cl-every (lambda (target)
                                    (string-match-p
                                     "\\`[[:alpha:]_][[:alnum:]_]*\\'" target))
                                  targets)
                  (error "Invalid Jinja for target: %s" target-source))
                (when (equal (nth 2 body-result) "else")
                  (setq end-result
                        (nl-llm-jinja--parse-sequence
                         tokens (1+ (nth 1 body-result)) '("endfor"))
                        else-body (car end-result)))
                (unless (equal (nth 2 end-result) "endfor")
                    (error "Unexpected token type"))
                (push (list 'for name (nl-llm-jinja--statement-expression expression)
                            body else-body filter-expression)
                      nodes)
                (setq index (1+ (nth 1 end-result))))))
           ((equal tag "filter")
            (let* ((filter-source (string-trim (substring (cdr token) (length "filter"))))
                   (_ (when (string-empty-p filter-source)
                        (error "Unexpected token: %%} of type 9")))
                   (_ (when (string-match
                             "\\`[[:alpha:]_][[:alnum:]_]*[[:space:]]+\\(.+\\)\\'"
                             filter-source)
                        (error "parser: Parser Error: Expected %%} (Got %s)"
                               (car (split-string (match-string 1 filter-source))))))
                   (filter-spec (nl-llm-jinja--parse-filter filter-source))
                   (body-result (nl-llm-jinja--parse-sequence
                                 tokens (1+ index) '("endfilter"))))
              (unless (equal (nth 2 body-result) "endfilter")
                    (error "Unexpected token type"))
              (push (list 'filter-block filter-spec (car body-result)) nodes)
              (setq index (1+ (nth 1 body-result)))) )
           ((equal tag "generation")
            (let ((body-result (nl-llm-jinja--parse-sequence
                                tokens (1+ index) '("endgeneration"))))
              (unless (equal (nth 2 body-result) "endgeneration")
                (error "Jinja generation block has no endgeneration"))
              (setq nodes (append (reverse (car body-result)) nodes)
                    index (1+ (nth 1 body-result)))))
           ((equal tag "call")
            (let* ((header (string-trim (substring (cdr token) (length "call"))))
                   (_ (when (string-empty-p header)
                        (error "Unexpected token: %%} of type 9")))
                   (_ (when (string-match
                             "\\`[[:alpha:]_][[:alnum:]_]*[[:space:]]*(\\(?:.\\|\n\\)*)[[:space:]]+\\(.+\\)\\'"
                             header)
                        (error "parser: Parser Error: Expected %%} (Got %s)"
                               (car (split-string (match-string 1 header))))))
                   (caller-parameters nil)
                   (callee-source header))
              (when (string-match
                     "\\`(\\([^)]*\\))[[:space:]]+\\(.*\\)\\'" header)
                (setq caller-parameters
                      (if (string-empty-p (string-trim (match-string 1 header)))
                          nil
                        (mapcar #'string-trim
                                (nl-llm-jinja--split-arguments
                                 (match-string 1 header))))
                      callee-source (match-string 2 header)))
              (let* ((callee (nl-llm-jinja--expression callee-source))
                     (body-result (nl-llm-jinja--parse-sequence
                                   tokens (1+ index) '("endcall"))))
                (unless (and (eq (car-safe callee) 'call)
                             (stringp (cadr callee)))
                  (error "parser: Parser Error: Expected ( (Got %%})"))
                (unless (equal (nth 2 body-result) "endcall")
                    (error "Unexpected token type"))
                (push (list 'call-block (cadr callee) (nth 2 callee)
                            caller-parameters (car body-result)) nodes)
                (setq index (1+ (nth 1 body-result))))))
           ((member tag '("break" "continue"))
            (push (list (intern tag)) nodes)
            (setq index (1+ index)))
           ((equal tag "macro")
            (unless (string-match
                     "\\`macro[[:space:]]+\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*(\\(\\(?:.\\|\n\\)*\\))[[:space:]]*\\'"
                     (cdr token))
              (if (string-equal (string-trim (cdr token)) "macro")
                  (error "Unexpected token: %%} of type 9")
                (if (string-match
                   "\\`macro[[:space:]]+[[:alpha:]_][[:alnum:]_]*[[:space:]]*\\'"
                   (cdr token))
                  (error "parser: Parser Error: Expected ( (Got %%})")
                  (if (string-match
                       "\\`macro[[:space:]]+[[:alpha:]_][[:alnum:]_]*[[:space:]]+\\(.+\\)\\'"
                       (cdr token))
                      (error "parser: Parser Error: Expected ( (Got %s)"
                             (car (split-string (match-string 1 (cdr token)))))
                    (error "Invalid Jinja macro statement: %s" (cdr token))))))
            (let* ((name (match-string 1 (cdr token)))
                   (source (match-string 2 (cdr token)))
                   (params (if (string-empty-p (string-trim source)) nil
                             (mapcar #'nl-llm-jinja--parse-macro-parameter
                                     (nl-llm-jinja--split-arguments source))))
                   (body-result (nl-llm-jinja--parse-sequence
                                 tokens (1+ index) '("endmacro"))))
              (unless (equal (nth 2 body-result) "endmacro")
                (error "Unexpected token type"))
              (push (list 'macro name params (car body-result)) nodes)
              (setq index (1+ (nth 1 body-result)))) )
           ((equal tag "set")
            (cond
             ((string-match
               "\\`set[[:space:]]+\\([[:alpha:]_][[:alnum:]_]*\\(?:\\.[[:alpha:]_][[:alnum:]_]*\\)*\\(?:[[:space:]]*,[[:space:]]*[[:alpha:]_][[:alnum:]_]*\\)*\\)[[:space:]]*=[[:space:]]*\\(\\(?:.\\|\n\\)+\\)\\'"
               (cdr token))
              (let ((target (match-string 1 (cdr token)))
                    (source (match-string 2 (cdr token))))
                (push (list 'set
                            (if (string-match-p "," target)
                                (cons 'unpack-target
                                      (mapcar #'string-trim
                                              (nl-llm-jinja--split-arguments
                                               target)))
                              (nl-llm-jinja--parse-path target))
                            (nl-llm-jinja--statement-expression source)) nodes)
                (setq index (1+ index))))
             ((string-match
               "\\`set[[:space:]]+\\([[:alpha:]_][[:alnum:]_]*\\(?:\\.[[:alpha:]_][[:alnum:]_]*\\)*\\)[[:space:]]*\\'"
               (cdr token))
              (let* ((target (match-string 1 (cdr token)))
                     (body-result (nl-llm-jinja--parse-sequence
                                   tokens (1+ index) '("endset"))))
                (unless (equal (nth 2 body-result) "endset")
                  (error "Unexpected token type"))
                (push (list 'set-block (nl-llm-jinja--parse-path target)
                            (car body-result)) nodes)
                (setq index (1+ (nth 1 body-result)))))
             ((string-match
               "\\`set[[:space:]]+[[:alpha:]_][[:alnum:]_]*[[:space:]]*=[[:space:]]*\\'"
               (cdr token))
              (error "parser: Parser Error: Expected expression (Got %%})"))
             ((string-match
               "\\`set[[:space:]].*[+*/%][[:space:]].*[[:space:]]*=[[:space:]]*.+\\'"
               (cdr token))
              (error "Invalid LHS inside assignment expression: BinaryExpression"))
             ((equal (string-trim (cdr token)) "set")
              (signal 'error
                      (list "parser: Parser Error: Expected expression (Got %})")))
             (t (error "Invalid Jinja set statement: %s" (cdr token)))) )
           (t (error "Unknown statement: %s" tag))))))
    (list (nreverse nodes) index done)))

(defun nl-llm-jinja--parse-macro-parameter (source)
  "Compile macro parameter SOURCE as a name and optional default."
  (if (string-match
       "\\`[[:space:]]*[[:alpha:]_][[:alnum:]_]*[[:space:]]*=[[:space:]]*\\'"
       source)
      (error "Unexpected token: ) of type 7")
    (if (string-match
       "\\`[[:space:]]*\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*=[[:space:]]*\\(.+\\)\\'"
       source)
      (cons (match-string 1 source)
            (nl-llm-jinja--parse-expression (match-string 2 source)))
    (if (string-match-p "\\`[[:space:]]*[[:alpha:]_][[:alnum:]_]*[[:space:]]*\\'" source)
        (cons (string-trim source) nl-llm-jinja--missing)
      (error "Invalid Jinja macro parameter: %s" source)))))

(defun nl-llm-jinja-compile (template)
  "Compile TEMPLATE to a reusable vector of literal and expression nodes."
  (unless (stringp template)
    (error "Jinja template must be a string"))
  (let* ((template (replace-regexp-in-string "\r\n?" "\n" template t t))
         (template (if (string-suffix-p "\n" template)
                       (substring template 0 -1)
                     template))
         (tokens (nl-llm-jinja--lex template))
         (parsed (nl-llm-jinja--parse-sequence tokens 0 nil)))
    (when (nth 2 parsed)
      (error "Unexpected Jinja end tag: %s" (nth 2 parsed)))
    (vconcat (car parsed))))

(defun nl-llm-jinja--parse-path (expression)
  "Parse an identifier, dotted members, and simple bracket access."
  (let ((length (length expression))
        (position 0)
        (path nil))
    (unless (string-match "\\`[[:alpha:]_][[:alnum:]_]*" expression)
      (error "Unsupported Jinja expression: %s" expression))
    (push (match-string 0 expression) path)
    (setq position (match-end 0))
    (while (< position length)
      (cond
       ((eq (aref expression position) ?.)
        (unless (and (string-match "\\.[[:alpha:]_][[:alnum:]_]*"
                                   expression position)
                     (= (match-beginning 0) position))
          (error "Invalid Jinja member expression: %s" expression))
        (push (substring expression (+ position 1) (match-end 0)) path)
        (setq position (match-end 0)))
       ((eq (aref expression position) ?\[)
        (let ((close (string-match "\\]" expression position)))
          (unless close
            (error "Unclosed Jinja index: %s" expression))
          (let ((key (string-trim (substring expression (1+ position) close))))
            (cond
             ((string-match-p "\\`[0-9]+\\'" key)
              (push (string-to-number key) path))
             ((and (> (length key) 1)
                   (memq (aref key 0) '(?\' ?\"))
                   (eq (aref key 0) (aref key (1- (length key)))))
              (push (substring key 1 -1) path))
             ((string-match-p "\\`[[:alpha:]_][[:alnum:]_]*\\'" key)
              (push key path))
             (t (error "Invalid Jinja index: %s" expression)))
            (setq position (1+ close)))))
       (t (error "Invalid Jinja expression: %s" expression))))
    (nreverse path)))

(defun nl-llm-jinja--lookup (name vars)
  "Look up NAME in alist, plist, or hash table VARS."
  (cond
   ((hash-table-p vars) (gethash name vars nl-llm-jinja--missing))
   ((and (listp vars) (keywordp (car-safe vars)))
    (let ((key (intern (concat ":" name))))
      (if (plist-member vars key) (plist-get vars key) nl-llm-jinja--missing)))
   ((listp vars)
    (let ((pair (assoc-string name vars)))
      (if pair (cdr pair) nl-llm-jinja--missing)))
   (t nl-llm-jinja--missing)))

(defun nl-llm-jinja--string-byte-elements (string)
  "Return STRING as one UTF-8 byte string value per byte, like b13726."
  (let* ((bytes (encode-coding-string string 'utf-8-unix t))
         (length (length bytes))
         (index 0)
         result)
    (while (< index length)
      (push (decode-coding-string (substring bytes index (1+ index))
                                  'utf-8-unix)
            result)
      (setq index (1+ index)))
    (nreverse result)))

(defun nl-llm-jinja--string-byte-slice (string indices)
  "Return UTF-8 byte positions INDICES from STRING as a Jinja string."
  (let ((bytes (encode-coding-string string 'utf-8-unix t)))
    (decode-coding-string
     (apply #'concat
            (mapcar (lambda (index)
                      (substring bytes index (1+ index)))
                    indices))
     'utf-8-unix)))

(defun nl-llm-jinja--member (value key &optional static)
  "Read KEY from VALUE, returning the missing sentinel when absent.
When STATIC is non-nil, resolve b13726 object methods before object keys."
  (cond
   ((eq value nl-llm-jinja--missing) nl-llm-jinja--missing)
   ((and static (stringp key) (member key nl-llm-jinja--object-method-names)
         (or (hash-table-p value)
             (and (consp value) (consp (car value))))
         (not (memq value nl-llm-jinja--namespace-objects)))
    (list 'nl-llm-jinja-builtin-function key value))
   ((hash-table-p value)
    (nl-llm-jinja--object-table-get value key nl-llm-jinja--missing))
   ((and (or (integerp key) (eq key t) (eq key :false)) (stringp value))
    (let* ((bytes (encode-coding-string value 'utf-8-unix t))
           (index (cond ((eq key t) 1) ((eq key :false) 0) (t key)))
           (index (if (< index 0) (+ (length bytes) index) index)))
      (if (and (>= index 0) (< index (length bytes)))
          (decode-coding-string (substring bytes index (1+ index))
                                'utf-8-unix)
        nl-llm-jinja--missing)))
   ((and (or (integerp key) (eq key t) (eq key :false))
         (nl-llm-jinja--array-like-p value))
    (let* ((values (nl-llm-jinja--array-values value))
           (index (cond ((eq key t) 1) ((eq key :false) 0) (t key)))
           (index (if (< index 0) (+ (length values) index) index)))
      (if (and (>= index 0) (< index (length values))) (nth index values)
        nl-llm-jinja--missing)))
   ((and (or (integerp key) (eq key t) (eq key :false))
         (listp value) (not (and (consp value) (consp (car value)))))
    (let* ((index (cond ((eq key t) 1) ((eq key :false) 0) (t key)))
           (index (if (< index 0) (+ (length value) index) index)))
      (if (and (>= index 0) (< index (length value))) (nth index value)
        nl-llm-jinja--missing)))
   ((listp value)
    (let ((pair (cl-find-if
                 (lambda (field)
                   (nl-llm-jinja--key-equal-p key (car field)))
                 value)))
      (if pair (cdr pair) nl-llm-jinja--missing)))
   (t nl-llm-jinja--missing)))

(defun nl-llm-jinja--resolve-path (path vars)
  "Resolve PATH in VARS."
  (let ((value (nl-llm-jinja--lookup (car path) vars)))
    (dolist (key (cdr path))
      (setq value (nl-llm-jinja--member value key)))
    value))

(defun nl-llm-jinja--ensure-no-keywords (name arguments)
  "Raise b13726's unexpected-keyword error for NAME and ARGUMENTS."
  (dolist (argument arguments)
    (when (nl-llm-jinja--keyword-argument-p argument)
      (signal 'error
              (list (format "Function '%s' got an unexpected keyword argument '%s'"
                            name (car argument)))))))

(defun nl-llm-jinja--ensure-keywords (name arguments allowed)
  "Raise b13726's unexpected-keyword error unless keys are in ALLOWED."
  (dolist (argument arguments)
    (when (and (nl-llm-jinja--keyword-argument-p argument)
               (not (member (car argument) allowed)))
      (signal 'error
              (list (format "Function '%s' got an unexpected keyword argument '%s'"
                            name (car argument)))))))

(defun nl-llm-jinja--unicode-whitespace-p (character)
  "Return whether CHARACTER is whitespace in b13726's Python strip set."
  (or (<= 9 character 13)
      (<= 28 character 32)
      (memq character '(#x85 #xa0 #x1680 #x2028 #x2029 #x202f #x205f #x3000))
      (<= #x2000 character #x200a)))

(defun nl-llm-jinja--strip-whitespace (string left right)
  "Strip b13726's Unicode whitespace from STRING on LEFT and RIGHT."
  (let ((start 0) (end (length string)))
    (when left
      (while (and (< start end)
                  (nl-llm-jinja--unicode-whitespace-p (aref string start)))
        (setq start (1+ start))))
    (when right
      (while (and (> end start)
                  (nl-llm-jinja--unicode-whitespace-p
                   (aref string (1- end))))
        (setq end (1- end))))
    (substring string start end)))

(defun nl-llm-jinja--ascii-case (string uppercase)
  "Change ASCII letters in STRING according to UPPERCASE."
  (mapconcat
   (lambda (character)
     (char-to-string
      (cond ((and uppercase (<= ?a character ?z)) (- character 32))
            ((and (not uppercase) (<= ?A character ?Z)) (+ character 32))
            (t character))))
   (string-to-list string) ""))

(defun nl-llm-jinja--keyword-argument-p (argument)
  "Return non-nil if evaluated ARGUMENT is a keyword/value pair."
  (and (consp argument) (stringp (car argument))))

(defun nl-llm-jinja--filter-argument (arguments name position)
  "Return keyword NAME or positional POSITION from filter ARGUMENTS."
  (let ((keyword (assoc-string name arguments)))
    (if keyword
        (cdr keyword)
      (let ((argument (nth position arguments)))
        (unless (nl-llm-jinja--keyword-argument-p argument) argument)))))

(defun nl-llm-jinja--raw-positional-argument-p (arguments position)
  "Return non-nil when raw ARGUMENTS has non-keyword POSITION."
  (and (< position (length arguments))
       (not (nl-llm-jinja--keyword-argument-p (nth position arguments)))))

(defun nl-llm-jinja--apply-string-method-filter (value name arguments)
  "Apply string method NAME to VALUE using evaluated filter ARGUMENTS."
  (nl-llm-jinja--eval
   (list 'method (list 'literal value) name
         (mapcar (lambda (argument)
                   (if (nl-llm-jinja--keyword-argument-p argument)
                       (list 'kw (car argument) (list 'literal (cdr argument)))
                     (list 'literal argument)))
                 arguments))
   nil))

(defun nl-llm-jinja--select-filter (value name arguments)
  "Apply select or reject filter NAME with b13726 argument and test rules."
  (let* ((attribute-filter (string-suffix-p "attr" name))
         (reject (or (equal name "reject") (equal name "rejectattr")))
         (test-position (if attribute-filter 1 0))
         (attribute (and attribute-filter (car arguments)))
         (test-name (nth test-position arguments))
         (test-argument (if (> (length arguments) (1+ test-position))
                            (nth (1+ test-position) arguments)
                          nl-llm-jinja--missing))
         (has-test (> (length arguments) test-position))
         (sequence (nl-llm-jinja--array-values value)))
    (when (and attribute-filter (null arguments))
      (signal 'error
              (list (format "Function '%s' expected between 2 and 999 arguments, got 1"
                            name))))
    (when (and attribute-filter (not (stringp attribute)))
      (nl-llm-jinja--typed-argument-error
       "St10shared_ptrIN5jinja14value_string_tEE" attribute name))
    (when (and has-test (not (stringp test-name)))
      (nl-llm-jinja--typed-argument-error
       "St10shared_ptrIN5jinja14value_string_tEE" test-name name))
    (when (and has-test
               (not (member test-name
                            '("boolean" "callable" "odd" "even" "false"
                              "true" "divisibleby" "string" "integer"
                              "float" "number" "iterable" "sequence"
                              "mapping" "lower" "upper" "none" "defined"
                              "undefined" "eq" "equalto" "ge" "gt"
                              "greaterthan" "lt" "lessthan" "ne" "in" "sameas"
                              "test" "escaped" "filter"))))
      (signal 'error
              (list (format "%s: unknown test '%s'" name test-name))))
    (when (and has-test
               (member test-name '("divisibleby" "eq" "equalto" "ge" "gt"
                                   "greaterthan" "lt" "lessthan" "ne" "in"
                                   "sameas"))
               (eq test-argument nl-llm-jinja--missing))
      (signal 'error
              (list (if (member test-name '("eq" "equalto" "ge" "gt"
                                            "greaterthan" "lt" "lessthan" "ne"))
                         "Function '' expected between 2 and 2 arguments, got 1"
                       "Function '' expected between 2 and 999 arguments, got 1"))))
    (when (and has-test
               (member test-name '("eq" "equalto" "ge" "gt"
                                   "greaterthan" "lt" "lessthan" "ne"))
               (> (- (length arguments) test-position) 2))
      (signal 'error
              (list (format "Function '' expected between 2 and 2 arguments, got %d"
                            (- (length arguments) test-position)))))
    (vconcat
     (cl-remove-if-not
      (lambda (item)
        (let* ((tested (if attribute-filter
                           (nl-llm-jinja--member item attribute)
                         item))
               (selected
                (if (not has-test)
                    (nl-llm-jinja--truthy-p tested)
                  (nl-llm-jinja--select-test-p test-name tested test-argument))))
          (if reject (not selected) selected)))
      sequence))))

(defun nl-llm-jinja--select-test-p (name value argument)
  "Apply built-in select test NAME to VALUE and ARGUMENT."
  (pcase name
    ("boolean" (or (eq value t) (eq value :false)))
    ("callable" (functionp value))
    ("odd"
     (unless (integerp value)
       (nl-llm-jinja--typed-argument-error
        "St10shared_ptrIN5jinja11value_int_tEE" value))
     (/= (% value 2) 0))
    ("even"
     (unless (integerp value)
       (nl-llm-jinja--typed-argument-error
        "St10shared_ptrIN5jinja11value_int_tEE" value))
     (= (% value 2) 0))
    ("false" (eq value :false))
    ("true" (eq value t))
    ("divisibleby"
     (when (eq argument nl-llm-jinja--missing)
       (signal 'error
               (list "Function '' expected between 2 and 999 arguments, got 1")))
     (unless (integerp argument)
       (nl-llm-jinja--typed-argument-error
        "St10shared_ptrIN5jinja11value_int_tEE" argument))
     (when (= argument 0)
       (signal 'error (list "divisibleby: division by zero")))
     (unless (integerp value)
       (nl-llm-jinja--typed-argument-error
        "St10shared_ptrIN5jinja11value_int_tEE" value))
     (or (= argument -1) (= (% value argument) 0)))
    ("string" (stringp value))
    ("integer" (integerp value))
    ("float" (floatp value))
    ("number" (or (integerp value) (floatp value)))
    ((or "iterable" "sequence")
     (or (stringp value) (nl-llm-jinja--array-like-p value) (hash-table-p value)
         (eq value nl-llm-jinja--missing)
         (and (listp value) (not (null value)))))
    ("mapping" (or (hash-table-p value)
                    (and (consp value) (consp (car value)))))
    ("lower"
     (unless (stringp value)
       (nl-llm-jinja--typed-argument-error
        "St10shared_ptrIN5jinja14value_string_tEE" value))
     (equal value (downcase value)))
    ("upper"
     (unless (stringp value)
       (nl-llm-jinja--typed-argument-error
        "St10shared_ptrIN5jinja14value_string_tEE" value))
     (equal value (upcase value)))
    ("none" (null value))
    ("defined" (not (eq value nl-llm-jinja--missing)))
    ("undefined" (eq value nl-llm-jinja--missing))
    ((or "eq" "equalto") (nl-llm-jinja--select-equal-p value argument))
    ("ne" (not (nl-llm-jinja--select-equal-p value argument)))
    ("sameas" (nl-llm-jinja--sameas-p value argument))
    ((or "ge" "gt" "greaterthan" "lt" "lessthan")
     (let ((operator (pcase name
                       ("ge" "ge")
                       ((or "gt" "greaterthan") "gt")
                       (_ "lt"))))
       (nl-llm-jinja--truthy-p
        (nl-llm-jinja--compare-test value argument operator))))
    ("in"
     (nl-llm-jinja--truthy-p
      (nl-llm-jinja--eval
       (list 'binary "in" (list 'literal value) (list 'literal argument)) nil)))
    ("test" (and (stringp value) (member value
                     '("boolean" "callable" "odd" "even" "false" "true"
                       "divisibleby" "string" "integer" "float" "number"
                       "iterable" "sequence" "mapping" "lower" "upper"
                       "none" "defined" "undefined" "eq" "equalto" "ge"
                       "gt" "greaterthan" "lt" "lessthan" "ne" "in"
                       "sameas" "test" "escaped" "filter"))))
    ("escaped" (error "NotImplemented: escaped test not implemented"))
    ("filter" (error "NotImplemented: filter test not implemented"))
    (_ nil)))

(defun nl-llm-jinja--select-equal-p (left right)
  "Compare select test values LEFT and RIGHT with b13726 equality."
  (cond ((and (numberp left) (numberp right))
         (= (nl-llm-jinja--as-float left) (nl-llm-jinja--as-float right)))
        ((and (stringp left) (or (stringp right) (numberp right)))
         (equal left (nl-llm-jinja--string right)))
        ((and (stringp right) (numberp left))
         (equal (nl-llm-jinja--string left) right))
        ((and (memq left '(t :false)) (memq right '(t :false))) (eq left right))
        (t (nl-llm-jinja--value-equal-p left right))))

(defun nl-llm-jinja--undefined-filter (name)
  "Return b13726 NAME's result when applied to an undefined value."
  (cond
   ((member name '("length" "sum" "wordcount")) 0)
   ((member name '("first" "last" "max" "min")) nl-llm-jinja--missing)
   ((member name '("items" "list" "map" "reject" "reverse" "select"
                   "selectattr" "rejectattr" "sort" "unique")) [])
   ((member name '("capitalize" "join" "lower" "replace" "safe" "string"
                   "trim"
                   "strip" "title" "truncate" "upper")) "")
   (t nl-llm-jinja--not-handled)))

(defun nl-llm-jinja--unknown-filter-error (name value)
  "Signal b13726's unknown-filter error for NAME applied to VALUE."
  (signal 'error
          (list (format "Unknown (built-in) filter '%s' for type %s%s"
                        name (nl-llm-jinja--value-type-name value)
                        (if (and (eq value nl-llm-jinja--missing)
                                 nl-llm-jinja--undefined-hint)
                            (format " (hint: '%s')"
                                    nl-llm-jinja--undefined-hint)
                          "")))))

(defun nl-llm-jinja--unknown-method-error (name value)
  "Signal the undefined-callee error for NAME on VALUE."
  (signal 'error
          (list (format "Callee is not a function: got Undefined (hint: '%s')"
                        (if (eq value nl-llm-jinja--missing)
                            "object_property"
                          name)))))

(defun nl-llm-jinja--filter (value name arguments)
  "Apply filter NAME with evaluated ARGUMENTS to VALUE."
  ;; `e' is the value.cpp shorthand for `escape', even though that builtin
  ;; currently has no receiver implementation and reports an unknown filter.
  (when (equal name "e") (setq name "escape"))
  (when (equal name "escape")
    (nl-llm-jinja--unknown-filter-error name value))
  (when (nl-llm-jinja--keyword-argument-p value)
    (signal 'error (list "KwArg has no builtins")))
  (when (and (stringp value)
             (member name '("first" "last" "reverse" "sort" "min" "max"
                            "unique" "select" "reject" "selectattr"
                            "rejectattr" "sum" "items" "keys" "values"
                            "list" "map" "dictsort")))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type String"
                          name))))
  (when (and (equal name "join") (stringp value))
    (signal 'error (list "NotImplemented: String join builtin not implemented")))
  (when (and (equal name "indent") (not (stringp value)))
    (signal 'error
            (list (format "Unknown (built-in) filter 'indent' for type %s%s"
                          (nl-llm-jinja--value-type-name value)
                          (if (and (eq value nl-llm-jinja--missing)
                                   nl-llm-jinja--undefined-hint)
                              (format " (hint: '%s')"
                                      nl-llm-jinja--undefined-hint)
                            "")))))
  (when (and (equal name "get")
             (not (or (hash-table-p value)
                      (and (consp value) (consp (car value))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'get' for type %s%s"
                          (nl-llm-jinja--value-type-name value)
                          (if (and (eq value nl-llm-jinja--missing)
                                   nl-llm-jinja--undefined-hint)
                              (format " (hint: '%s')"
                                      nl-llm-jinja--undefined-hint)
                            "")))))
  (when (and (equal name "dictsort")
             (not (or (hash-table-p value)
                      (and (consp value) (consp (car value))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'dictsort' for type %s%s"
                          (nl-llm-jinja--value-type-name value)
                          (if (and (eq value nl-llm-jinja--missing)
                                   nl-llm-jinja--undefined-hint)
                              (format " (hint: '%s')"
                                      nl-llm-jinja--undefined-hint)
                            "")))))
  (when (and (equal name "abs") (not (numberp value)))
    (signal 'error
            (list (format "Unknown (built-in) filter 'abs' for type %s%s"
                          (nl-llm-jinja--value-type-name value)
                          (if (and (eq value nl-llm-jinja--missing)
                                   nl-llm-jinja--undefined-hint)
                              (format " (hint: '%s')"
                                      nl-llm-jinja--undefined-hint)
                            "")))))
  (when (and (equal name "sum")
             (not (eq value nl-llm-jinja--missing))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'sum' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (equal name "sort")
             (not (eq value nl-llm-jinja--missing))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'sort' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (member name '("min" "max"))
             (not (eq value nl-llm-jinja--missing))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type %s"
                          name (nl-llm-jinja--value-type-name value)))))
  (when (and (equal name "unique")
             (not (eq value nl-llm-jinja--missing))
             (not (null value))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'unique' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (equal name "map")
             (not (eq value nl-llm-jinja--missing))
             (not (null value))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'map' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (equal name "reverse")
             (not (eq value nl-llm-jinja--missing))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'reverse' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (member name '("first" "last"))
             (not (eq value nl-llm-jinja--missing))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type %s"
                          name (nl-llm-jinja--value-type-name value)))))
  (when (and (member name '("length" "count"))
             (not (eq value nl-llm-jinja--missing))
             (not (or (stringp value)
                      (nl-llm-jinja--array-like-p value)
                      (hash-table-p value)
                      (and (consp value) (listp value)))))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type %s"
                          (if (equal name "count") "length" name)
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (equal name "list")
             (not (eq value nl-llm-jinja--missing))
             (not (or (hash-table-p value)
                      (and (consp value) (consp (car value)))
                      (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'list' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (member name '("keys" "values" "items"))
             (not (and (equal name "items")
                       (or (null value)
                           (eq value nl-llm-jinja--missing))))
             (not (or (hash-table-p value)
                      (and (consp value) (consp (car value))))))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type %s%s"
                          name (nl-llm-jinja--value-type-name value)
                          (if (and (eq value nl-llm-jinja--missing)
                                   nl-llm-jinja--undefined-hint)
                              (format " (hint: '%s')"
                                      nl-llm-jinja--undefined-hint)
                            "")))))
  (when (equal name "join")
    (cond
     ((or (hash-table-p value)
          (and (consp value) (consp (car value))))
      (signal 'error (list "NotImplemented: object join not implemented")))
     ((or (eq value nl-llm-jinja--missing)
          (nl-llm-jinja--array-like-p value)
          (and (consp value) (listp value) (not (consp (car value)))))
      (let ((argument-count (length arguments)))
        (dolist (argument arguments)
          (when (and (nl-llm-jinja--keyword-argument-p argument)
                     (not (member (car argument) '("d" "attribute"))))
            (signal 'error
                    (list (format "Function 'join' got an unexpected keyword argument '%s'"
                                  (car argument))))))
        (unless (<= argument-count 2)
          (signal 'error
                  (list (format "Function 'join' expected between 1 and 3 arguments, got %d"
                                (1+ argument-count)))))))
     ((not (or (nl-llm-jinja--array-like-p value)
               (and (consp value) (listp value)
                    (not (consp (car value))))))
      (signal 'error
              (list (format "Unknown (built-in) filter 'join' for type %s%s"
                            (nl-llm-jinja--value-type-name value)
                            (if (and (eq value nl-llm-jinja--missing)
                                     nl-llm-jinja--undefined-hint)
                                (format " (hint: '%s')"
                                        nl-llm-jinja--undefined-hint)
                              "")))))))
  (when (and (member name '("select" "reject" "selectattr" "rejectattr"))
             (not (eq value nl-llm-jinja--missing))
             (not (null value))
             (not (or (nl-llm-jinja--array-like-p value)
                      (and (consp value) (listp value)
                           (not (consp (car value)))))))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type %s"
                          name (nl-llm-jinja--value-type-name value)))))
  (when (and (equal name "safe")
             (or (nl-llm-jinja--array-like-p value) (hash-table-p value)
                 (and (consp value) (consp (car value)))))
    (signal 'error
            (list (format "Unknown (built-in) filter 'safe' for type %s"
                          (nl-llm-jinja--value-type-name value)))))
  (when (and (member name '("int" "float"))
             (not (or (numberp value) (stringp value)
                      (eq value t) (eq value :false))))
    (signal 'error
            (list (format "Unknown (built-in) filter '%s' for type %s%s"
                          name (nl-llm-jinja--value-type-name value)
                          (if (and (eq value nl-llm-jinja--missing)
                                   nl-llm-jinja--undefined-hint)
                              (format " (hint: '%s')"
                                      nl-llm-jinja--undefined-hint)
                            "")))))
  (when (eq value nl-llm-jinja--missing)
    (cond
     ((member name '("capitalize" "lower" "title" "upper"))
      (nl-llm-jinja--ensure-no-keywords name arguments)
      (unless (null arguments)
        (signal 'error
                (list (format "Function '%s' expected between 1 and 1 arguments, got %d"
                              name (1+ (length arguments)))))))
     ((member name '("trim" "strip"))
      (nl-llm-jinja--ensure-keywords "strip" arguments '("chars"))
      (unless (<= (1+ (length arguments)) 2)
        (signal 'error
                (list (format "Function 'strip' expected between 1 and 2 arguments, got %d"
                              (1+ (length arguments)))))))))
  (let ((undefined-result
         (cond ((and (equal name "unique") (null value)) [])
               ((and (equal name "map") (null value)) [])
               ((and (member name '("select" "reject" "selectattr" "rejectattr"))
                     (null value)) [])
               ((eq value nl-llm-jinja--missing)
                (nl-llm-jinja--undefined-filter name)))))
    (if (and undefined-result
             (not (eq undefined-result nl-llm-jinja--not-handled)))
        undefined-result
      (when (and (eq value nl-llm-jinja--missing)
                 (eq undefined-result nl-llm-jinja--not-handled)
                 (not (equal name "default")))
        (signal 'error
                (list (format "Unknown (built-in) filter '%s' for type Undefined%s"
                              name
                              (if nl-llm-jinja--undefined-hint
                                  (format " (hint: '%s')"
                                          nl-llm-jinja--undefined-hint)
                                "")))))
      (pcase name
    ("abs" (if (and (integerp value)
                    (= value -9223372036854775808))
               value
             (cond ((and (floatp value) (= value 0.0)) value)
                   ((numberp value) (abs value))
                   (t (error "Jinja abs filter requires a number")))))
    ("int"
     (let* ((keyword-default (assoc-string "default" arguments))
            (keyword-base (assoc-string "base" arguments))
            (default (if keyword-default (cdr keyword-default)
                       (if (nl-llm-jinja--raw-positional-argument-p
                            arguments 0)
                           (car arguments) 0)))
            (base-supplied
             (or keyword-base
                 (nl-llm-jinja--raw-positional-argument-p arguments 1)))
            (base (if keyword-base (cdr keyword-base)
                    (if (nl-llm-jinja--raw-positional-argument-p arguments 1)
                        (cadr arguments) nl-llm-jinja--missing))))
       (cond ((numberp value) (truncate value))
             ((eq value t) 1)
             ((or (null value) (eq value :false)) 0)
             ((stringp value)
              (let* ((base (if base-supplied
                               (nl-llm-jinja--as-int-argument base)
                             10))
                     (parsed (or (nl-llm-jinja--parse-integer value base)
                                 (nl-llm-jinja--parse-int-float value nil))))
                (if parsed parsed (nl-llm-jinja--as-int-argument default))))
             (t default))))
    ("float"
     (let* ((keyword-default (assoc-string "default" arguments))
            (default (if keyword-default (cdr keyword-default)
                       (if (nl-llm-jinja--raw-positional-argument-p
                            arguments 0)
                           (car arguments) 0.0))))
       (cond ((numberp value) (float value))
             ((eq value t) 1.0)
             ((or (null value) (eq value :false)) 0.0)
             ((stringp value)
              (or (nl-llm-jinja--parse-float-prefix value)
                  (nl-llm-jinja--as-float-argument default)))
             (t (nl-llm-jinja--as-float-argument default)))))
    ((or "upper" "lower" "trim" "strip")
     (when (member name '("upper" "lower"))
       (nl-llm-jinja--ensure-no-keywords name arguments)
       (unless (null arguments)
         (signal 'error
                 (list (format "Function '%s' expected between 1 and 1 arguments, got %d"
                               name (1+ (length arguments)))))))
      (when (member name '("trim" "strip"))
        (nl-llm-jinja--ensure-keywords "strip" arguments '("chars"))
        (unless (<= (1+ (length arguments)) 2)
          (signal 'error
                  (list (format "Function 'strip' expected between 1 and 2 arguments, got %d"
                                (1+ (length arguments)))))))
     (let ((string (nl-llm-jinja--string value)))
       (pcase name
         ("upper" (nl-llm-jinja--ascii-case string t))
         ("lower" (nl-llm-jinja--ascii-case string nil))
         (_ (let ((chars (nl-llm-jinja--filter-argument arguments "chars" 0)))
              (when (and chars (not (null chars)) (not (stringp chars)))
                (signal 'error (list "strip() argument must be None or str")))
              (if chars
                (let ((characters (string-to-list chars))
                      (start 0) (end (length string)))
                  (while (and (< start end)
                              (memq (aref string start) characters))
                    (setq start (1+ start)))
                  (while (and (> end start)
                              (memq (aref string (1- end)) characters))
                    (setq end (1- end)))
                  (substring string start end))
                (nl-llm-jinja--strip-whitespace string t t)))))))
    ("capitalize"
     (nl-llm-jinja--ensure-no-keywords name arguments)
     (unless (null arguments)
       (signal 'error
               (list (format "Function 'capitalize' expected between 1 and 1 arguments, got %d"
                             (1+ (length arguments))))))
     (let ((string (nl-llm-jinja--ascii-case
                    (nl-llm-jinja--string value) nil)))
       (if (string-empty-p string) string
         (concat (nl-llm-jinja--ascii-case (substring string 0 1) t)
                 (substring string 1)))))
    ("title"
     (nl-llm-jinja--ensure-no-keywords name arguments)
     (unless (null arguments)
       (signal 'error
               (list (format "Function 'title' expected between 1 and 1 arguments, got %d"
                             (1+ (length arguments))))))
     (let ((start-word t))
       (mapconcat
        (lambda (character)
          (let ((text (char-to-string character)))
            (if (memq character '(32 9 10 11 12 13))
                (progn (setq start-word t) text)
              (prog1 (if start-word (nl-llm-jinja--ascii-case text t) text)
                (setq start-word nil)))))
        (string-to-list (nl-llm-jinja--ascii-case
                         (nl-llm-jinja--string value) nil)) "")))
    ((or "length" "count")
     (cond ((eq value nl-llm-jinja--missing) 0)
           ((stringp value) (string-bytes value))
           ((nl-llm-jinja--tuple-p value)
            (length (nl-llm-jinja--array-values value)))
           ((nl-llm-jinja--array-like-p value)
            (length (nl-llm-jinja--array-values value)))
           ((listp value) (length value))
           ((hash-table-p value) (hash-table-count value))
           (t (error "Jinja length filter requires a sequence or mapping"))))
    ((or "default" "d")
     (let* ((fallback-argument (car arguments))
            (fallback fallback-argument)
            (keyword-boolean (assoc-string "boolean" arguments))
            (argument-count (1+ (length arguments)))
            (boolean-arg (if keyword-boolean (cdr keyword-boolean)
                           (let ((argument (cadr arguments)))
                             (unless (nl-llm-jinja--keyword-argument-p argument)
                               argument))))
            (check-bool (and boolean-arg
                             (nl-llm-jinja--truthy-p boolean-arg))))
       (unless (<= 2 argument-count 3)
         (signal 'error
                 (list (format "Function 'default' expected between 2 and 3 arguments, got %d"
                               argument-count))))
       (if (if check-bool (not (nl-llm-jinja--truthy-p value))
             (or (eq value nl-llm-jinja--missing) (null value)))
           fallback value)))
    ("join"
     (if (eq value nl-llm-jinja--missing)
         ""
       (let* ((positional arguments)
              (keyword-delimiter (assoc-string "d" arguments))
              (keyword-attribute (assoc-string "attribute" arguments))
              (separator (if keyword-delimiter (cdr keyword-delimiter)
                           (if (nl-llm-jinja--raw-positional-argument-p
                                positional 0)
                               (car positional) "")))
              (attribute-present
               (or keyword-attribute
                   (nl-llm-jinja--raw-positional-argument-p positional 1)))
              (attribute (if keyword-attribute (cdr keyword-attribute)
                           (if (nl-llm-jinja--raw-positional-argument-p
                                positional 1)
                               (cadr positional) nl-llm-jinja--missing)))
              (sequence (cond ((nl-llm-jinja--array-like-p value)
                               (nl-llm-jinja--array-values value))
                              ((and (consp value) (listp value)
                                    (not (consp (car value)))) value)
                              (t [])))
              (result nil))
         (dolist (item sequence)
           (let ((item (if attribute-present
                           (nl-llm-jinja--member item attribute)
                         item)))
             (unless (or (stringp item) (integerp item) (floatp item))
               (signal 'error
                       (list "join() can only join arrays of strings or numerics")))
             (push (nl-llm-jinja--string item) result)))
         (mapconcat #'identity (nreverse result)
                    (nl-llm-jinja--string separator)))))
    ("get" (nl-llm-jinja--mapping-method value "get" arguments))
    ("replace"
     (unless (<= 3 (+ 1 (length arguments)) 999)
       (signal 'error
               (list (format "Function 'replace' expected between 3 and 999 arguments, got %d"
                             (+ 1 (length arguments))))))
     (let* ((old-value (car arguments))
            (new-value (cadr arguments))
            (count-value (nth 2 arguments))
            (old-text
             (progn
               (unless (stringp old-value)
                 (if (nl-llm-jinja--keyword-argument-p old-value)
                     (error "Function 'replace' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got KwArg")
                   (nl-llm-jinja--typed-argument-error
                    "St10shared_ptrIN5jinja14value_string_tEE" old-value "replace")))
               old-value))
            (new-text
             (progn
               (unless (stringp new-value)
                 (if (nl-llm-jinja--keyword-argument-p new-value)
                     (error "Function 'replace' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got KwArg")
                   (nl-llm-jinja--typed-argument-error
                    "St10shared_ptrIN5jinja14value_string_tEE" new-value "replace")))
               new-value))
            (text (nl-llm-jinja--string value))
            (old (encode-coding-string old-text 'utf-8-unix t))
            (new (encode-coding-string new-text 'utf-8-unix t))
            (bytes (encode-coding-string text 'utf-8-unix t))
            (count (if (nthcdr 2 arguments)
                       (if (nl-llm-jinja--keyword-argument-p count-value)
                           (error "KwArg is not an int value")
                         (nl-llm-jinja--as-int-argument count-value))
                     -1))
            (position 0) (parts nil))
       (if (or (= count 0) (equal old new))
           text
         (if (string-empty-p old)
             (let* ((insertions (if (> count 0) (min (1+ (length bytes)) count)
                                  (1+ (length bytes))))
                    (index 0))
               (while (< index (length bytes))
                 (when (< index insertions) (push new parts))
                 (push (substring bytes index (1+ index)) parts)
                 (setq index (1+ index)))
               (when (> insertions (length bytes)) (push new parts))
               (decode-coding-string (apply #'concat (nreverse parts))
                                     'utf-8-unix))
           (let ((case-fold-search nil) (remaining count))
             (while (and (/= remaining 0)
                         (string-match (regexp-quote old) bytes position))
               (push (substring bytes position (match-beginning 0)) parts)
               (push new parts)
               (setq position (match-end 0))
               (when (> remaining 0) (setq remaining (1- remaining))))
             (push (substring bytes position) parts)
             (decode-coding-string (apply #'concat (nreverse parts))
                                   'utf-8-unix))))))
    ("reverse"
     (let ((result
            (vconcat
     (reverse (if (nl-llm-jinja--array-like-p value)
                  (nl-llm-jinja--array-values value) value)))))
       (if (nl-llm-jinja--tuple-p value)
           (nl-llm-jinja--mark-tuple result)
         result)))
    ((or "min" "max")
     (when (> (length arguments) 3)
       (signal 'error
               (list (format "Function '%s' expected between 1 and 4 arguments, got %d"
                             name (1+ (length arguments))))))
     (let* ((sequence (cond ((nl-llm-jinja--array-like-p value)
                             (nl-llm-jinja--array-values value))
                            ((and (consp value) (listp value)
                                  (not (consp (car value)))) value)
                            (t nil)))
            (case-keyword (assoc-string "case_sensitive" arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (case-sensitive (if case-keyword (nl-llm-jinja--truthy-p
                                              (cdr case-keyword))
                              (and (nl-llm-jinja--raw-positional-argument-p
                                    arguments 0)
                                   (nl-llm-jinja--truthy-p (car arguments)))))
            (attribute-present
             (or attribute-keyword
                 (nl-llm-jinja--raw-positional-argument-p arguments 1)))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (if (nl-llm-jinja--raw-positional-argument-p
                              arguments 1)
                             (cadr arguments) nl-llm-jinja--missing)))
            (result nl-llm-jinja--missing))
       (dolist (item sequence)
         (let* ((item-key (if attribute-present
                              (if (and (hash-table-p item)
                                       (not (or (stringp attribute)
                                                (numberp attribute))))
                                  nl-llm-jinja--missing
                                (nl-llm-jinja--member item attribute))
                            item))
                (result-key (if (and attribute-present
                                     (not (eq result nl-llm-jinja--missing)))
                                (if (and (hash-table-p result)
                                         (not (or (stringp attribute)
                                                  (numberp attribute))))
                                    nl-llm-jinja--missing
                                  (nl-llm-jinja--member result attribute))
                              result))
                (item-key (if (and (stringp item-key) (not case-sensitive))
                              (nl-llm-jinja--ascii-case item-key nil) item-key))
                (result-key (if (and (stringp result-key) (not case-sensitive))
                                (nl-llm-jinja--ascii-case result-key nil)
                              result-key)))
         (when (or (eq result nl-llm-jinja--missing)
                   (if (equal name "min")
                       (nl-llm-jinja--value-sort-less-p item-key result-key)
                     (nl-llm-jinja--value-sort-less-p result-key item-key)))
           (setq result item))))
       result))
    ("sort"
     (when (> (length arguments) 3)
       (signal 'error
               (list (format "Function 'sort' expected between 1 and 4 arguments, got %d"
                             (1+ (length arguments))))))
     (let* ((sequence (cond ((nl-llm-jinja--array-like-p value)
                             (nl-llm-jinja--array-values value))
                            ((and (consp value) (listp value)
                                  (not (consp (car value)))) value)
                            (t nil)))
            (reverse-keyword (assoc-string "reverse" arguments))
            (case-keyword (assoc-string "case_sensitive" arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (reverse (if reverse-keyword (nl-llm-jinja--truthy-p
                                          (cdr reverse-keyword))
                       (and (nl-llm-jinja--raw-positional-argument-p
                             arguments 0)
                            (nl-llm-jinja--truthy-p (car arguments)))))
            (case-sensitive (if case-keyword (nl-llm-jinja--truthy-p
                                              (cdr case-keyword))
                              (and (nl-llm-jinja--raw-positional-argument-p
                                    arguments 1)
                                   (nl-llm-jinja--truthy-p (cadr arguments)))))
            (attribute-present
             (or attribute-keyword
                 (nl-llm-jinja--raw-positional-argument-p arguments 2)))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (if (nl-llm-jinja--raw-positional-argument-p
                              arguments 2)
                             (nth 2 arguments) nl-llm-jinja--missing))))
       (let ((result
              (vconcat
               (cl-stable-sort
                sequence
                (lambda (left right)
                  (let ((a (if attribute-present
                               (if (and (hash-table-p left)
                                        (not (or (stringp attribute)
                                                 (numberp attribute))))
                                   nl-llm-jinja--missing
                                 (nl-llm-jinja--member left attribute))
                             left))
                        (b (if attribute-present
                               (if (and (hash-table-p right)
                                        (not (or (stringp attribute)
                                                 (numberp attribute))))
                                   nl-llm-jinja--missing
                                 (nl-llm-jinja--member right attribute))
                             right)))
                    (when (and (stringp a) (stringp b) (not case-sensitive))
                      (setq a (nl-llm-jinja--ascii-case a nil)
                            b (nl-llm-jinja--ascii-case b nil)))
                    (if reverse
                        (nl-llm-jinja--value-sort-less-p b a)
                      (nl-llm-jinja--value-sort-less-p a b))))))))
         (if (nl-llm-jinja--tuple-p value)
             (nl-llm-jinja--mark-tuple result)
           result))))
    ("unique"
     (when (> (length arguments) 2)
       (signal 'error
               (list (format "Function 'unique' expected between 1 and 3 arguments, got %d"
                             (1+ (length arguments))))))
     (let* ((sequence (cond ((nl-llm-jinja--array-like-p value)
                             (nl-llm-jinja--array-values value))
                            ((and (consp value) (listp value)
                                  (not (consp (car value)))) value)
                            (t nil)))
            (case-keyword (assoc-string "case_sensitive" arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (case-sensitive (if case-keyword (nl-llm-jinja--truthy-p
                                              (cdr case-keyword))
                              (and (nl-llm-jinja--raw-positional-argument-p
                                    arguments 0)
                                   (nl-llm-jinja--truthy-p (car arguments)))))
            (attribute-present
             (or attribute-keyword
                 (nl-llm-jinja--raw-positional-argument-p arguments 1)))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (if (nl-llm-jinja--raw-positional-argument-p
                              arguments 1)
                             (cadr arguments) nl-llm-jinja--missing)))
            (seen (make-hash-table :test 'equal))
            (result nil))
       (dolist (item sequence)
         (let ((key (if attribute-present
                        (if (and (hash-table-p item)
                                 (not (or (stringp attribute)
                                          (numberp attribute))))
                            nl-llm-jinja--missing
                          (nl-llm-jinja--member item attribute))
                      item)))
           (when (and (stringp key) (not case-sensitive))
             (setq key (nl-llm-jinja--ascii-case key nil)))
           (let ((bucket-keys (nl-llm-jinja--unique-bucket-keys key)))
             (unless (cl-some (lambda (bucket) (gethash bucket seen))
                              bucket-keys)
               (dolist (bucket bucket-keys)
                 (puthash bucket t seen))
               (push item result)))))
       (vconcat (nreverse result))))
    ("map"
     (when (null arguments)
       (signal 'error
               (list "Function 'map' expected between 2 and 999 arguments, got 1")))
     (let* ((sequence (cond ((nl-llm-jinja--array-like-p value)
                             (nl-llm-jinja--array-values value))
                            ((and (consp value) (listp value)
                                  (not (consp (car value)))) value)
                            (t nil)))
            (filter-mode (not (nl-llm-jinja--keyword-argument-p (car arguments))))
            (positional (cl-remove-if #'nl-llm-jinja--keyword-argument-p arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (default-keyword (assoc-string "default" arguments))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (if (and (not filter-mode)
                                  (nl-llm-jinja--raw-positional-argument-p
                                   arguments 0))
                             (car arguments)
                           nl-llm-jinja--missing)))
            (default (if default-keyword (cdr default-keyword)
                       nl-llm-jinja--missing))
            (filter-name (car positional))
            (filter-arguments (cdr arguments)))
       (when (and filter-mode (not (stringp filter-name)))
         (signal 'error (list "map: filter name must be a string")))
       (let ((result
              (vconcat
               (mapcar (lambda (item)
                         (if filter-mode
                             (nl-llm-jinja--filter
                              item filter-name filter-arguments)
                           (let ((member (if (and (hash-table-p item)
                                                  (not (or (stringp attribute)
                                                           (numberp attribute))))
                                             nl-llm-jinja--missing
                                           (nl-llm-jinja--member item attribute))))
                             (if (eq member nl-llm-jinja--missing)
                                 default member))))
                       sequence))))
         (if (nl-llm-jinja--tuple-p value)
             (nl-llm-jinja--mark-tuple result)
           result))))
    ((or "select" "reject" "selectattr" "rejectattr")
     (nl-llm-jinja--select-filter value name arguments))
    ("sum"
     (let* ((positional arguments)
            (attribute-keyword (assoc-string "attribute" arguments))
            (start-keyword (assoc-string "start" arguments))
            (attribute-present
             (or attribute-keyword
                 (nl-llm-jinja--raw-positional-argument-p positional 0)))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (if (nl-llm-jinja--raw-positional-argument-p
                              positional 0)
                             (car positional)
                           nl-llm-jinja--missing)))
            (start (if start-keyword (cdr start-keyword)
                     (if (nl-llm-jinja--raw-positional-argument-p
                          positional 1)
                         (cadr positional) 0))))
       (dolist (argument arguments)
         (when (and (nl-llm-jinja--keyword-argument-p argument)
                    (not (member (car argument) '("attribute" "start"))))
           (signal 'error
                   (list (format "Function 'sum' got an unexpected keyword argument '%s'"
                                 (car argument))))))
       (when (> (length arguments) 2)
         (signal 'error
                 (list (format "Function 'sum' expected between 1 and 3 arguments, got %d"
                               (1+ (length arguments))))))
       (let ((sequence (cond ((nl-llm-jinja--array-like-p value)
                              (nl-llm-jinja--array-values value))
                             ((and (consp value) (listp value)
                                   (not (consp (car value)))) value)
                             (t (signal 'error
                                        (list (format "Function 'sum' expected value of type N4jinja11value_arrayE, got %s"
                                                      (nl-llm-jinja--value-type-name value)))))))
             (is-float (floatp start))
             (total (if (eq start nl-llm-jinja--missing) 0.0
                      (nl-llm-jinja--as-float-argument start))))
         (dolist (item sequence)
           (let ((number (if attribute-present
                             (if (and (hash-table-p item)
                                      (not (or (stringp attribute)
                                               (numberp attribute))))
                                 nl-llm-jinja--missing
                               (nl-llm-jinja--member item attribute))
                           item)))
             (when (eq number nl-llm-jinja--missing)
               (signal 'error
                       (list (format "sum: %s has no attribute '%s'"
                                     (nl-llm-jinja--value-type-name item)
                                     (cond ((stringp attribute) attribute)
                                           ((null attribute) "None")
                                           ((eq attribute t) "True")
                                           ((eq attribute :false) "False")
                                           ((numberp attribute)
                                            (nl-llm-jinja--string attribute))
                                           (t (error "%s is not a string value"
                                                     (nl-llm-jinja--value-type-name attribute))))))))
             (unless (or (integerp number) (floatp number))
               (signal 'error
                       (list (format "sum: unsupported operand type %s"
                                     (nl-llm-jinja--value-type-name number)))))
             (setq is-float (or is-float (floatp number))
                   total (+ total (nl-llm-jinja--as-float number)))))
         (if is-float total (nl-llm-jinja--float-to-int total)))))
    ("dictsort" (nl-llm-jinja--mapping-method value "dictsort" arguments))
    ("first"
     (cond ((and (vectorp value) (> (length value) 0)) (aref value 0))
           ((and (listp value) value) (car value))
           ((and (stringp value) (> (length value) 0)) (substring value 0 1))
           (t nl-llm-jinja--missing)))
    ("last"
     (cond ((and (vectorp value) (> (length value) 0))
            (aref value (1- (length value))))
           ((and (listp value) value) (car (last value)))
           ((and (stringp value) (> (length value) 0))
            (substring value (1- (length value))))
           (t nl-llm-jinja--missing)))
    ("wordcount"
     (if (eq value nl-llm-jinja--missing) 0
       (signal 'error
               (list "Unknown (built-in) filter 'wordcount' for type String"))))
    ((or "string" "safe")
     (if (null value) "None" (nl-llm-jinja--string value)))
    ((or "list" "keys")
     (cond ((hash-table-p value) (vconcat (nl-llm-jinja--hash-keys value)))
           ((and (consp value) (consp (car value)))
            (vconcat (mapcar #'car value)))
           ((nl-llm-jinja--array-like-p value)
            (vconcat (nl-llm-jinja--array-values value)))
           ((listp value) (vconcat value))
           ((stringp value) (vconcat (mapcar #'char-to-string
                                             (string-to-list value))))
           (t (error "Jinja %s filter requires an iterable" name))))
    ((or "values" "items")
     (if (and (equal name "items") (null value))
         []
       (let ((pairs (cond ((hash-table-p value)
                         (let (result)
                           (maphash (lambda (key item)
                                      (push (cons key item) result)) value)
                           (nreverse result)))
                        ((and (consp value) (consp (car value))) value)
                        (t (error "Jinja %s filter requires a mapping" name)))))
       (vconcat (mapcar (lambda (pair)
                          (if (equal name "items")
                              (vector (car pair) (cdr pair))
                            (cdr pair))) pairs)))))
    ("indent"
     (when (> (length arguments) 3)
       (signal 'error
               (list (format "Function 'indent' expected between 1 and 4 arguments, got %d"
                             (1+ (length arguments))))))
     (let* ((width-arg (nl-llm-jinja--filter-argument arguments "width" 0))
            (first-arg (nl-llm-jinja--filter-argument arguments "first" 1))
            (blank-arg (nl-llm-jinja--filter-argument arguments "blank" 2))
            (width width-arg)
            (first (and first-arg
                        (nl-llm-jinja--truthy-p first-arg)))
            (blank (and blank-arg
                        (nl-llm-jinja--truthy-p blank-arg)))
            (indent (cond ((and (integerp width) (< width 0))
                           (signal 'error (list "basic_string::_M_replace_aux")))
                          ((integerp width) (make-string width ?\s))
                          ((stringp width) width)
                          (t "    ")))
            (lines (split-string value "\n" nil))
            (trailing (and (> (length value) 0)
                           (eq (aref value (1- (length value))) ?\n)))
            (index 0))
       (unless (stringp value)
         (error "Jinja indent filter requires a string"))
       (concat
        (mapconcat (lambda (line)
                     (prog1
                         (concat (if (if (= index 0) first
                                       (or blank (not (string-empty-p line))))
                                     indent "") line)
                       (setq index (1+ index))))
                   (if trailing (butlast lines) lines) "\n")
        (if trailing
            (concat "\n" (if blank indent "")) ""))))
    ("tojson"
     (when (> (length arguments) 4)
       (signal 'error
               (list (format
                      "Function 'tojson' expected between 1 and 5 arguments, got %d"
                      (1+ (length arguments))))))
     (let ((ensure-ascii (nl-llm-jinja--filter-argument
                          arguments "ensure_ascii" 0))
           (indent (nl-llm-jinja--filter-argument arguments "indent" 1))
           (separators (nl-llm-jinja--filter-argument
                        arguments "separators" 2))
           (sort-keys (nl-llm-jinja--filter-argument
                       arguments "sort_keys" 3)))
       (let* ((indent
              (if (integerp indent)
                  (let ((n (logand indent #xffffffff)))
                    (if (>= n #x80000000) (- n #x100000000) n))
                -1))
              (ensure-ascii (nl-llm-jinja--as-bool ensure-ascii))
              (sort-keys (nl-llm-jinja--as-bool sort-keys))
              (separator-list
               (and (vectorp separators) (not (stringp separators))
                    (mapcar #'nl-llm-jinja--as-string
                            (append separators nil))))
              (item-separator (or (car separator-list)
                                  (if (>= indent 0) "," ", ")))
              (key-separator (or (cadr separator-list) ": ")))
         (nl-llm-jinja--json-formatted
          value ensure-ascii indent item-separator key-separator sort-keys 0))))
    ("slice"
     (let ((positional arguments))
       (unless (or (stringp value) (nl-llm-jinja--array-like-p value)
                   (and (consp value) (not (consp (car value)))))
         (signal 'error
                 (list (format "Unknown (built-in) filter 'slice' for type %s"
                               (nl-llm-jinja--value-type-name value)))))
       (when (> (length positional) 3)
         (signal 'error
                 (list (format "Function 'slice' expected between 1 and 4 arguments, got %d"
                               (1+ (length positional))))))
       (let ((keyword (cl-find-if #'nl-llm-jinja--keyword-argument-p
                                  positional)))
         (when keyword
           (signal 'error
                   (list "Function 'slice' expected value of type St10shared_ptrIN5jinja11value_int_tEE, got KwArg"))))
       (when (null positional)
         (signal 'error
                 (list "Function 'slice' expected between 2 and 999 arguments, got 1")))
       (dolist (argument positional)
         (unless (integerp argument)
           (nl-llm-jinja--typed-argument-error
            "St10shared_ptrIN5jinja11value_int_tEE" argument "slice")))
       (unless (= (length positional) 3)
         (error "Undefined is not an int value"))
       (nl-llm-jinja--eval
        (list 'slice (list 'literal value)
              (mapcar (lambda (item) (list 'literal item)) positional)) nil)))
    ((or "isalnum" "startswith" "endswith" "split" "rsplit"
         "lstrip" "rstrip" "format")
     (if (stringp value)
         (nl-llm-jinja--apply-string-method-filter value name arguments)
       (nl-llm-jinja--unknown-filter-error name value)))
    (_ (nl-llm-jinja--unknown-filter-error name value))))))

(defun nl-llm-jinja--unicode-space-p (character)
  "Return non-nil when CHARACTER is Python-compatible Unicode whitespace."
  (or (and (<= #x09 character) (<= character #x0d))
      (and (<= #x1c character) (<= character #x20))
      (memq character '(#x85 #xa0 #x1680 #x2028 #x2029 #x202f #x205f #x3000))
      (and (<= #x2000 character) (<= character #x200a))))

(defun nl-llm-jinja--strip-unicode-whitespace (string)
  "Strip b13726/Python Unicode whitespace from both ends of STRING."
  (let ((start 0)
        (end (length string)))
    (while (and (< start end)
                (nl-llm-jinja--unicode-space-p (aref string start)))
      (setq start (1+ start)))
    (while (and (< start end)
                (nl-llm-jinja--unicode-space-p (aref string (1- end))))
      (setq end (1- end)))
    (substring string start end)))

(defun nl-llm-jinja--parse-integer (string base)
  "Parse STRING as an integer using Jinja integer BASE semantics."
  (unless (and (integerp base) (or (= base 0) (<= 2 base 36)))
    (error "int() base must be 0 or between 2 and 36"))
  (let* ((string (nl-llm-jinja--strip-unicode-whitespace string))
         (sign (if (and (> (length string) 0)
                        (memq (aref string 0) '(?+ ?-)))
                   (prog1 (if (= (aref string 0) ?-) -1 1)
                     (setq string (substring string 1)))
                 1))
         (radix base)
         (prefix-base (and (> (length string) 2)
                           (= (aref string 0) ?0)
                           (pcase (downcase (substring string 1 2))
                             ("x" 16) ("o" 8) ("b" 2)))))
    (when (= radix 0)
      (setq radix 10))
    (when (and prefix-base (or (= base 0) (= base prefix-base))
               (or (= prefix-base 16)
                   (string-match-p "[[:alnum:]]" (substring string 2 3))))
      (setq radix prefix-base
            string (substring string 2)))
    (when (and (> (length string) 0) (<= 2 radix 36))
      (let ((position 0) (number 0) (valid t))
        (while (and valid (< position (length string)))
          (let* ((character (aref string position))
                 (digit (cond ((and (>= character ?0) (<= character ?9))
                               (- character ?0))
                              ((and (>= character ?a) (<= character ?z))
                               (+ 10 (- character ?a)))
                              ((and (>= character ?A) (<= character ?Z))
                               (+ 10 (- character ?A))))))
            (if (and digit (< digit radix))
                (setq number (+ (* number radix) digit))
              (setq valid nil)))
          (setq position (1+ position)))
        (when (and valid (<= -9223372036854775808
                             (* sign number)
                             9223372036854775807))
          (* sign number))))))

(defun nl-llm-jinja--parse-int-float (string default)
  "Parse floating numeric STRING for int conversion, otherwise DEFAULT."
  (let ((value-string (nl-llm-jinja--strip-unicode-whitespace string)))
    (when (and (not (string-match-p "[xX]" value-string))
               (string-match-p
                "\\`\\(?:[-+]?[0-9]+\\(?:\\.[0-9]*\\)?\\|[-+]?\\.[0-9]+\\)\\(?:[eE][-+]?[0-9]+\\)?\\'"
                value-string)
               (string-match-p "[0-9]" value-string))
      (let ((number (string-to-number value-string)))
        (if (and (>= number -9223372036854775808.0)
                 (< number 9223372036854775808.0))
            (nl-llm-jinja--float-to-int (float number))
          default)))))

(defun nl-llm-jinja--as-int-argument (value)
  "Convert numeric VALUE as the b13726 `value::as_int' method does."
  (cond ((integerp value) value)
        ((floatp value)
         (if (or (isnan value)
                 (equal value (read "1.0e+INF"))
                 (equal value (read "-1.0e+INF")))
             0
           (nl-llm-jinja--float-to-int value)))
        ((eq value t) 1)
        ((eq value :false) 0)
        (t (error "%s%s is not an int value"
                  (nl-llm-jinja--value-type-name value)
                  (if (and (eq value nl-llm-jinja--missing)
                           nl-llm-jinja--undefined-hint)
                      (format " (hint: '%s')" nl-llm-jinja--undefined-hint)
                    "")))))

(defun nl-llm-jinja--as-float-argument (value)
  "Convert numeric VALUE as b13726 `value::as_float' does."
  (cond ((floatp value) value)
        ((integerp value)
         (let ((converted (float value)))
           (if (= (nl-llm-jinja--float-to-int converted) value) converted
             (read (if (< value 0) "-1.0e+INF" "1.0e+INF")))))
        ((eq value t) 1.0)
        ((eq value :false) 0.0)
        (t (error "%s%s is not a float value"
                  (nl-llm-jinja--value-type-name value)
                  (if (and (eq value nl-llm-jinja--missing)
                           nl-llm-jinja--undefined-hint)
                      (format " (hint: '%s')" nl-llm-jinja--undefined-hint)
                    "")))))

(defun nl-llm-jinja--parse-float-prefix (string)
  "Parse the leading floating value in STRING like C++ std::stod.
Return nil when STRING has no valid numeric prefix."
  (let ((case-fold-search t))
    (cond
     ((string-match "\\`[[:space:]]*\\([-+]?\\)inf\\(?:inity\\)?" string)
      (read (if (equal (match-string 1 string) "-")
                "-1.0e+INF" "1.0e+INF")))
     ((string-match "\\`[[:space:]]*\\([-+]?\\)nan\\(?:([[:alnum:]_]+)\\)?" string)
      (read (if (equal (match-string 1 string) "-")
                "-0.0e+NaN" "0.0e+NaN")))
     ((string-match
       "\\`[[:space:]]*\\([-+]?\\)0x\\([[:xdigit:]]*\\(?:\\.[[:xdigit:]]*\\)?\\)\\(?:p\\([-+]?[0-9]+\\)\\)?"
       string)
      (let* ((sign (if (equal (match-string 1 string) "-") -1.0 1.0))
             (mantissa (match-string 2 string))
             (exponent (if (match-string 3 string)
                           (string-to-number (match-string 3 string)) 0))
             (dot (string-match "\\." mantissa))
             (whole (if dot (substring mantissa 0 dot) mantissa))
             (fraction (if dot (substring mantissa (1+ dot)) ""))
             (number (if (string-empty-p whole) 0.0
                       (float (string-to-number whole 16))))
             (place 16.0))
        (when (and (string-empty-p whole) (string-empty-p fraction))
          (setq number 0.0))
        (when number
          (dolist (character (string-to-list fraction))
            (setq number (+ number (* (/ (float (nl-llm-jinja--hex-digit character))
                                       place)))
                  place (* place 16.0)))
          (setq number (* sign number))
          (unless (= exponent 0)
            (setq number
                  (condition-case nil
                      (* number (expt 2.0 exponent))
                    (arith-error (if (> exponent 0)
                                     (read "1.0e+INF") 0.0)))))
          (unless (nl-llm-jinja--float-range-error-p
                   number (string-match-p "[1-9a-f]" (downcase mantissa)))
            number))))
     ((string-match
       "\\`[[:space:]]*[-+]?\\(?:[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][-+]?[0-9]+\\)?"
       string)
      (let* ((number-text (match-string 0 string))
             (number (float (string-to-number number-text)))
             (mantissa (car (split-string number-text "[eE]"))))
        (unless (nl-llm-jinja--float-range-error-p
                 number (string-match-p "[1-9]" mantissa))
          number))))))

(defun nl-llm-jinja--float-range-error-p (number nonzero-mantissa)
  "Return non-nil if parsed float NUMBER would make std::stod throw.
NONZERO-MANTISSA says whether a zero result came from nonzero input."
  (or (equal number (read "1.0e+INF"))
      (equal number (read "-1.0e+INF"))
      (and nonzero-mantissa
           (< (abs number) 2.2250738585072014e-308))))

(defun nl-llm-jinja--hex-digit (character)
  "Return hexadecimal value of CHARACTER."
  (cond ((and (>= character ?0) (<= character ?9)) (- character ?0))
        ((and (>= character ?a) (<= character ?f)) (+ 10 (- character ?a)))
        (t (+ 10 (- character ?A)))))

(defun nl-llm-jinja--json-string (string &optional ensure-ascii)
  "Return STRING as a quoted JSON string, optionally escaping non-ASCII."
  (concat "\""
          (mapconcat
           (lambda (character)
             (pcase character
               (?\" "\\\"")
               (?\\ "\\\\")
               (?\b "\\b")
               (?\f "\\f")
               (?\n "\\n")
               (?\r "\\r")
               (?\t "\\t")
               (_ (cond ((eq (char-charset character) 'eight-bit)
                         (char-to-string character))
                        ((< character 32) (format "\\u%04x" character))
                        ((and ensure-ascii (> character #x7f))
                         (if (> character #xffff)
                             (let ((code (- character #x10000)))
                               (concat (format "\\u%04x" (+ #xd800 (ash code -10)))
                                       (format "\\u%04x" (+ #xdc00 (logand code #x3ff)))))
                           (format "\\u%04x" character)))
                        (t (char-to-string character))))))
           (string-to-list string) "")
          "\""))

(defun nl-llm-jinja--json-object-key (key)
  "Return KEY's string value as b13726 does for JSON object keys."
  (cond
   ((eq key nl-llm-jinja--missing)
    (error "%s is not a string value"
           (if nl-llm-jinja--undefined-hint
               (format "Undefined (hint: '%s')" nl-llm-jinja--undefined-hint)
             "Undefined")))
   ((null key) "None")
   (t (nl-llm-jinja--string key))))

(defun nl-llm-jinja--json (value &optional ensure-ascii sort-keys)
  "Serialize VALUE with the default spacing used by llama.cpp tojson."
  (cond
   ((nl-llm-jinja--keyword-argument-p value) "null")
   ((eq value :false) "false")
   ((eq value t) "true")
   ((null value) "null")
   ((floatp value) (nl-llm-jinja--float-json value))
   ((numberp value) (number-to-string value))
   ((stringp value) (nl-llm-jinja--json-string value ensure-ascii))
   ((hash-table-p value)
    (let (pairs)
      (maphash (lambda (key item)
                 (push (cons (nl-llm-jinja--json-object-key key) item)
                       pairs)) value)
      (when sort-keys
        (setq pairs (sort pairs (lambda (a b) (string< (car a) (car b))))))
      (concat "{" (mapconcat
                   (lambda (pair)
                     (concat (nl-llm-jinja--json-string (car pair) ensure-ascii) ": "
                             (nl-llm-jinja--json (cdr pair) ensure-ascii sort-keys)))
                   (nreverse pairs) ", ") "}")))
   ((and (listp value)
         (or (null value) (consp (car-safe value))))
    (let ((pairs value))
      (when sort-keys
        (setq pairs (sort (copy-sequence pairs)
                          (lambda (a b)
                            (string< (format "%s" (car a))
                                     (format "%s" (car b)))))))
    (concat "{" (mapconcat
                 (lambda (pair)
                   (concat (nl-llm-jinja--json-string
                            (nl-llm-jinja--json-object-key (car pair))
                            ensure-ascii) ": "
                           (nl-llm-jinja--json (cdr pair) ensure-ascii sort-keys)))
                 pairs ", ") "}")))
   ((nl-llm-jinja--array-like-p value)
    (concat "[" (mapconcat (lambda (item)
                             (nl-llm-jinja--json item ensure-ascii sort-keys))
                           (nl-llm-jinja--array-values value) ", ") "]"))
   ((listp value)
    (concat "[" (mapconcat (lambda (item)
                             (nl-llm-jinja--json item ensure-ascii sort-keys))
                           value ", ") "]"))
   (t (error "Unsupported value for Jinja tojson"))))

(defun nl-llm-jinja--json-formatted
    (value ensure-ascii indent item-separator key-separator sort-keys depth)
  "Serialize VALUE like llama.cpp tojson with its formatting options.
ENSURE-ASCII escapes non-ASCII characters.  INDENT below zero selects
compact output; ITEM-SEPARATOR and KEY-SEPARATOR are the selected
separators.  DEPTH tracks recursive containers."
  (let ((newline (if (>= indent 0) "\n" ""))
        (prefix (if (> indent 0) (make-string (* depth indent) ?\s) "")))
    (cond
     ((or (nl-llm-jinja--keyword-argument-p value)
          (eq value :false) (eq value t) (null value)
          (numberp value) (stringp value))
      (nl-llm-jinja--json value ensure-ascii sort-keys))
     ((and (>= depth 128)
           (or (hash-table-p value)
               (and (consp value) (consp (car value)))
               (nl-llm-jinja--array-like-p value)))
      (error "value is nested more than 128 levels deep"))
     ((or (hash-table-p value)
          (and (consp value) (consp (car value))))
      (let (pairs)
        (cond
         ((hash-table-p value)
          (maphash (lambda (key item)
                     (push (cons (nl-llm-jinja--json-object-key key) item)
                           pairs)) value)
          (setq pairs (nreverse pairs)))
         (t (setq pairs (copy-sequence value))))
        (when sort-keys
          (setq pairs
                (sort pairs
                      (lambda (left right)
                        (string< (format "%s" (car left))
                                 (format "%s" (car right)))))))
        (if (null pairs) "{}"
          (concat "{" newline
                  (mapconcat
                   (lambda (pair)
                     (concat prefix
                             (if (> indent 0) (make-string indent ?\s) "")
                             (nl-llm-jinja--json-string
                              (nl-llm-jinja--json-object-key (car pair))
                              ensure-ascii)
                             key-separator
                             (nl-llm-jinja--json-formatted
                              (cdr pair) ensure-ascii indent item-separator
                              key-separator sort-keys (1+ depth))))
                   pairs (concat item-separator newline))
                  newline prefix "}"))))
     ((or (nl-llm-jinja--array-like-p value)
          (and (consp value) (not (consp (car value)))))
      (let ((items (if (nl-llm-jinja--array-like-p value)
                       (nl-llm-jinja--array-values value) value)))
        (if (null items) "[]"
          (concat "[" newline
                  (mapconcat
                   (lambda (item)
                     (concat prefix
                             (if (> indent 0) (make-string indent ?\s) "")
                             (nl-llm-jinja--json-formatted
                              item ensure-ascii indent item-separator
                              key-separator sort-keys (1+ depth))))
                   items (concat item-separator newline))
                  newline prefix "]"))))
     (t "null"))))

(defun nl-llm-jinja--json-indent (json indent)
  "Pretty-print flat JSON string JSON with INDENT spaces per level."
  (let ((position 0) (length (length json)) (depth 0)
        (in-string nil) (escaped nil) (output (list)) (previous nil))
    (while (< position length)
      (let ((character (aref json position)))
        (cond
         (in-string
          (push (char-to-string character) output)
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character ?\") (setq in-string nil))))
         ((eq character ?\")
          (setq in-string t)
          (push (char-to-string character) output))
         ((memq character '(?\{ ?\[))
          (setq depth (1+ depth))
          (push (char-to-string character) output)
          (unless (and (< (1+ position) length)
                       (or (and (eq character ?\{)
                                (eq (aref json (1+ position)) ?\}))
                           (and (eq character ?\[)
                                (eq (aref json (1+ position)) ?\]))))
            (push (concat "\n" (make-string (* depth indent) ?\s)) output)))
         ((memq character '(?\} ?\]))
          (unless (memq previous '(?\{ ?\[))
            (push (concat "\n" (make-string (* (1- depth) indent) ?\s)) output))
          (setq depth (1- depth))
          (push (char-to-string character) output))
         ((eq character ?,)
          (push (concat ",\n" (make-string (* depth indent) ?\s)) output)
          (when (and (< (1+ position) length)
                     (eq (aref json (1+ position)) ?\s))
            (setq position (1+ position))))
         (t (push (char-to-string character) output)))
        (unless (memq character '(32 9 10 13))
          (setq previous character)))
      (setq position (1+ position)))
    (apply #'concat (nreverse output))))

(defun nl-llm-jinja--json-separators (json separators)
  "Apply the two strings in SEPARATORS to flat JSON string JSON."
  (unless (and (vectorp separators) (= (length separators) 2)
               (stringp (aref separators 0)) (stringp (aref separators 1)))
    (error "Jinja tojson separators must be a pair of strings"))
  (let ((position 0) (length (length json)) (in-string nil) (escaped nil)
        (output (list)))
    (while (< position length)
      (let ((character (aref json position)))
        (cond
         (in-string
          (push (char-to-string character) output)
          (cond (escaped (setq escaped nil))
                ((eq character ?\\) (setq escaped t))
                ((eq character ?\") (setq in-string nil))))
         ((eq character ?\")
          (setq in-string t)
          (push (char-to-string character) output))
         ((eq character ?,)
          (push (aref separators 0) output)
          (when (and (< (1+ position) length)
                     (eq (aref json (1+ position)) ?\s))
            (setq position (1+ position))))
         ((eq character ?:)
          (push (aref separators 1) output)
          (when (and (< (1+ position) length)
                     (eq (aref json (1+ position)) ?\s))
            (setq position (1+ position))))
         (t (push (char-to-string character) output))))
      (setq position (1+ position)))
    (apply #'concat (nreverse output))))

(defun nl-llm-jinja--eval-call-arguments (arguments vars)
  "Evaluate call ARGUMENTS in VARS, expanding `*' and `**' forms."
  (let (result)
    (dolist (argument arguments)
      (pcase (car-safe argument)
        ('unpack
         (let ((value (nl-llm-jinja--eval (cadr argument) vars)))
           (if (nl-llm-jinja--array-like-p value)
               (setq result
                     (nconc result
                            (nl-llm-jinja--array-values value)))
             (error "Argument after * must be an array, got %s"
                    (nl-llm-jinja--argument-value-type-name value)))))
        ('kw-unpack
         (let ((value (nl-llm-jinja--eval (cadr argument) vars)))
           (cond
            ((hash-table-p value)
             (maphash (lambda (key item)
                        (unless (stringp key)
                          (error "Keyword argument key must be a string, got %s"
                                 (nl-llm-jinja--argument-value-type-name key)))
                        (setq result (nconc result (list (cons key item))))) value))
            ((and (consp value) (consp (car value)))
             (dolist (pair value)
               (unless (and (consp pair) (stringp (car pair)))
                 (error "Keyword argument key must be a string, got %s"
                        (nl-llm-jinja--argument-value-type-name
                         (car-safe pair))))
               (setq result (nconc result (list pair)))))
            (t (error "Argument after ** must be an object, got %s"
                      (nl-llm-jinja--argument-value-type-name value))))))
        (_ (setq result
                 (nconc result (list (nl-llm-jinja--eval argument vars)))))))
    result))

(defun nl-llm-jinja--apply-macro (macro arguments &optional caller call-vars)
  "Apply compiled MACRO to evaluated ARGUMENTS and return its output.
When CALLER is non-nil, bind it as the macro's caller function."
  (when (>= nl-llm-jinja--macro-depth 128)
    (error "macro calls are nested more than 128 levels deep"))
  (let ((nl-llm-jinja--macro-depth (1+ nl-llm-jinja--macro-depth))
        (max-lisp-eval-depth (max max-lisp-eval-depth 10000)))
    (let* ((macro-name (nth 1 macro))
         (params (nth 2 macro))
         (body (nth 3 macro))
         (captured (nth 4 macro))
         (vars (if (hash-table-p captured)
                   (copy-hash-table captured)
                 captured))
         (index 0))
    (when caller
      (setq vars (nl-llm-jinja--bind vars "caller" caller)))
    (dolist (parameter params)
      (let* ((name (car parameter))
             (keyword (cl-find-if
                       (lambda (argument)
                         (and (eq (car argument) 'kw)
                              (equal (cadr argument) name)))
                       arguments))
             (argument (nth index arguments))
             (value (cond (keyword (nth 2 keyword))
                          ((and argument (eq (car argument) 'pos)
                                (< index (length arguments)))
                           (cadr argument))
                          ((< index (length arguments)) nl-llm-jinja--missing)
                          ((not (eq (cdr parameter) nl-llm-jinja--missing))
                           (nl-llm-jinja--eval (cdr parameter)
                                               (or call-vars captured)))
                          (t (signal 'error
                                     (list (format
                                            "Not enough arguments provided to '%s'"
                                            macro-name)))))))
        (setq vars (nl-llm-jinja--bind vars name value)))
      (setq index (1+ index)))
      (nl-llm-jinja--render-nodes body vars))))

(defun nl-llm-jinja--apply-caller (caller arguments)
  "Render CALLER's block with evaluated positional and keyword ARGUMENTS."
  (when (>= nl-llm-jinja--macro-depth 128)
    (error "macro calls are nested more than 128 levels deep"))
  (let ((nl-llm-jinja--macro-depth (1+ nl-llm-jinja--macro-depth))
        (max-lisp-eval-depth (max max-lisp-eval-depth 10000)))
    (let* ((parameters (nth 1 caller))
           (body (nth 2 caller))
           (captured (nth 3 caller))
           (vars (if (hash-table-p captured)
                     (copy-hash-table captured)
                   captured))
           (index 0))
      (dolist (name parameters)
        (let* ((keyword (assoc-string name arguments))
               (argument (nth index arguments))
               (value (cond (keyword (cdr keyword))
                            ((and argument
                                  (not (nl-llm-jinja--keyword-argument-p
                                        argument)))
                             argument)
                            (t (signal 'error
                                       (list "Not enough arguments provided to 'caller'"))))))
          (setq vars (nl-llm-jinja--bind vars name value))
          (setq index (1+ index))))
      (nl-llm-jinja--render-nodes body vars))))

(defun nl-llm-jinja--merge-object-fields (fields)
  "Return ordered object FIELDS with later duplicate keys replacing values."
  (let ((index (make-hash-table :test 'equal))
        (result nil))
    (dolist (field fields)
      (let* ((key (car field))
             (bucket (nl-llm-jinja--object-key-bucket key))
             (existing (gethash bucket index)))
        (unless bucket
          (error "Object key of unhashable type: %s"
                 (nl-llm-jinja--value-type-name key)))
        (if existing
            (setcdr existing (cdr field))
          (let ((copy (cons key (cdr field))))
            (puthash bucket copy index)
            (push copy result)))))
    (nreverse result)))

(defun nl-llm-jinja--object-key-bucket (key)
  "Return a hashable canonical bucket for primitive Jinja object KEY."
  (cond
   ((or (eq key t) (eq key :false))
    (list :number (if (eq key t) 1 0)))
   ((integerp key) (list :number key))
   ((floatp key)
    (if (condition-case nil (= key (truncate key)) (error nil))
        (list :number (truncate key))
      (list :number key)))
   ((stringp key) (list :string key))
   ((null key) '(:none))
   ((nl-llm-jinja--tuple-p key)
    (let ((valid t) (items nil))
      (dolist (item (append key nil))
        (let ((bucket (nl-llm-jinja--object-key-bucket item)))
          (if bucket
              (push bucket items)
            (setq valid nil))))
      (when valid (cons :tuple (nreverse items)))))
   (t nil)))

(defun nl-llm-jinja--object-has-key-p (object key)
  "Return whether OBJECT contains hashable KEY using b13726 key equality."
  (not (eq (nl-llm-jinja--object-table-get
            object key nl-llm-jinja--missing)
           nl-llm-jinja--missing)))

(defun nl-llm-jinja--object-table-get (object key default)
  "Look up KEY in hash-table OBJECT using b13726 key equality or DEFAULT."
  (let ((bucket (nl-llm-jinja--object-key-bucket key)))
    (unless bucket
      (error "Object key of unhashable type: %s"
             (nl-llm-jinja--value-type-name key)))
    (let* ((direct (gethash key object nl-llm-jinja--missing))
           (equivalents
            (cond
             ((eq key t) '(1 1.0))
             ((eq key :false) '(0 0.0))
             ((integerp key)
              (let ((float-key (float key)))
                (append (cond ((= key 0) (list :false))
                              ((= key 1) (list t)))
                        (when (equal bucket
                                     (nl-llm-jinja--object-key-bucket float-key))
                          (list float-key)))))
             ((floatp key)
              (let ((integer-key (nl-llm-jinja--float-to-int key)))
                (when (equal bucket
                             (nl-llm-jinja--object-key-bucket integer-key))
                  (append (cond ((= integer-key 0) (list :false))
                                ((= integer-key 1) (list t)))
                          (list integer-key)))))))
           (found direct))
      (while (and (eq found nl-llm-jinja--missing) equivalents)
        (setq found (gethash (pop equivalents) object nl-llm-jinja--missing)))
      (if (eq found nl-llm-jinja--missing) default found))))

(defun nl-llm-jinja--eval-macro-arguments (arguments vars)
  "Evaluate macro ARGUMENTS in VARS while preserving keyword boundaries."
  (let (result)
    (dolist (argument arguments)
      (pcase (car-safe argument)
        ('kw
         (push (list 'kw (cadr argument)
                     (nl-llm-jinja--eval (nth 2 argument) vars)) result))
        ('kw-unpack
         (let ((value (nl-llm-jinja--eval (cadr argument) vars)))
           (let ((pairs
                  (cond
                   ((hash-table-p value)
                    (let (pairs)
                      (maphash (lambda (key item)
                                 (push (cons key item) pairs)) value)
                      (nreverse pairs)))
                   ((and (consp value) (consp (car value))) value)
                   (t (error "Argument after ** must be an object, got %s"
                             (nl-llm-jinja--argument-value-type-name value))))))
             (dolist (pair pairs)
               (unless (stringp (car-safe pair))
                 (error "Keyword argument key must be a string, got %s"
                        (nl-llm-jinja--argument-value-type-name
                         (car-safe pair))))
               (push (list 'kw (car pair) (cdr pair)) result)))))
        ('unpack
         (let ((value (nl-llm-jinja--eval (cadr argument) vars)))
           (unless (nl-llm-jinja--array-like-p value)
             (error "Argument after * must be an array, got %s"
                    (nl-llm-jinja--argument-value-type-name value)))
           (dolist (item (nl-llm-jinja--array-values value))
             (push (list 'pos item) result))))
        (_ (push (list 'pos (nl-llm-jinja--eval argument vars)) result))))
    (nreverse result)))

(defun nl-llm-jinja--strftime-format (format)
  "Return FORMAT with Emacs-only strftime directives preserved literally."
  (let ((index 0) (length (length format)) parts)
    (while (< index length)
      (if (not (eq (aref format index) ?%))
          (progn
            (push (char-to-string (aref format index)) parts)
            (setq index (1+ index)))
        (cond
         ((and (< (1+ index) length)
               (eq (aref format (1+ index)) ?%))
          (push "%%" parts)
          (setq index (+ index 2)))
         ((or (and (<= (+ index 5) length)
                   (equal (substring format index (+ index 5)) "%:::z"))
              (and (<= (+ index 4) length)
                   (equal (substring format index (+ index 4)) "%::z"))
              (and (<= (+ index 3) length)
                   (equal (substring format index (+ index 3)) "%:z"))
              (and (<= (+ index 2) length)
                   (equal (substring format index (+ index 2)) "%N")))
          (let ((end (cond ((and (<= (+ index 5) length)
                                 (equal (substring format index (+ index 5))
                                        "%:::z")) (+ index 5))
                           ((and (<= (+ index 4) length)
                                 (equal (substring format index (+ index 4))
                                        "%::z")) (+ index 4))
                           ((and (<= (+ index 3) length)
                                 (equal (substring format index (+ index 3))
                                        "%:z")) (+ index 3))
                           (t (+ index 2)))))
            (push (concat "%%" (substring format (1+ index) end)) parts)
            (setq index end)))
         (t
          (push "%" parts)
          (setq index (1+ index))))))
    (apply #'concat (nreverse parts))))

(defun nl-llm-jinja--eval (expression vars)
  "Evaluate compiled EXPRESSION in VARS."
  (pcase (car-safe expression)
    ('var
     (let ((value (nl-llm-jinja--resolve-path (cdr expression) vars)))
       (when (eq value nl-llm-jinja--missing)
         (if (and (= (length (cdr expression)) 1)
                  (nl-llm-jinja--builtin-function-p (cadr expression)))
             (setq value (list 'nl-llm-jinja-builtin-function
                               (cadr expression)))
           (setq nl-llm-jinja--undefined-hint
                 (mapconcat #'identity (cdr expression) "."))))
       value))
    ('literal (cadr expression))
    ('index
     (nl-llm-jinja--member
      (nl-llm-jinja--eval (nth 1 expression) vars)
      (nl-llm-jinja--eval (nth 2 expression) vars)))
    ('member
     (nl-llm-jinja--member
      (nl-llm-jinja--eval (nth 1 expression) vars) (nth 2 expression) t))
    ('unary
     (let ((value (nl-llm-jinja--eval (nth 2 expression) vars)))
       (unless (numberp value)
         (error "Jinja unary %s requires a number" (nth 1 expression)))
       (if (equal (nth 1 expression) "-") (- value) value)))
    ('conditional
     (if (nl-llm-jinja--truthy-p (nl-llm-jinja--eval (nth 1 expression) vars))
         (nl-llm-jinja--eval (nth 2 expression) vars)
       (nl-llm-jinja--eval (nth 3 expression) vars)))
    ('select
     (if (nl-llm-jinja--truthy-p (nl-llm-jinja--eval (nth 2 expression) vars))
         (nl-llm-jinja--eval (nth 1 expression) vars)
       nl-llm-jinja--missing))
    ('tuple (nl-llm-jinja--mark-tuple
             (vconcat (mapcar (lambda (item)
                                (nl-llm-jinja--eval item vars))
                              (cdr expression)))))
    ('list (let ((items (mapcar (lambda (item)
                                  (nl-llm-jinja--eval item vars))
                                (cdr expression))))
             (if items (vconcat items) (nl-llm-jinja--make-empty-array))))
    ('mapping
     (let (fields)
       (dolist (pair (cdr expression))
         (let* ((key (nl-llm-jinja--eval (car pair) vars))
                (value (nl-llm-jinja--eval (cdr pair) vars))
                (existing (cl-find-if
                           (lambda (field)
                             (nl-llm-jinja--key-equal-p key (car field)))
                           fields)))
           (nl-llm-jinja--as-string key)
           (unless (nl-llm-jinja--object-key-bucket key)
             (error "Object key of unhashable type: %s"
                    (nl-llm-jinja--value-type-name key)))
           (if existing
               (setcdr existing value)
             (push (cons key value) fields))))
       (or (nreverse fields) (make-hash-table :test 'equal))))
    ('slice
     (let* ((value (nl-llm-jinja--eval (nth 1 expression) vars))
            (fields (nth 2 expression))
            (start (and (car fields)
                        (nl-llm-jinja--eval (car fields) vars)))
            (stop (and (cadr fields)
                       (nl-llm-jinja--eval (cadr fields) vars)))
            (step (and (nth 2 fields)
                       (nl-llm-jinja--eval (nth 2 fields) vars)))
            (length (cond ((stringp value) (string-bytes value))
                          ((nl-llm-jinja--array-like-p value)
                           (length (nl-llm-jinja--array-values value)))
                          ((listp value) (length value))
                          (t (error "Jinja slice requires a sequence"))))
            (step (or step 1)))
       (unless (integerp step) (error "Jinja slice step must be an integer"))
       (when (= step 0) (error "Jinja slice step cannot be zero"))
       (unless (or (null start) (integerp start))
         (error "Jinja slice start must be an integer"))
       (unless (or (null stop) (integerp stop))
         (error "Jinja slice stop must be an integer"))
       (if (= length 0)
           (cond ((stringp value) "")
                 ((nl-llm-jinja--tuple-p value)
                  nl-llm-jinja--empty-tuple)
                 (t []))
         (let* ((start (or start (if (> step 0) 0 (1- length))))
              (stop (or stop (if (> step 0) length -1)))
              (start (if (> step 0)
                         (if (< start 0) (max 0 (+ length start))
                           (min start length))
                       (if (< start 0) (max 0 (+ length start))
                         (min start (1- length)))))
              (stop (if (> step 0)
                        (if (< stop 0) (max 0 (+ length stop))
                          (min stop length))
                      (if (< stop -1) (max -1 (+ length stop))
                        (min stop (1- length)))))
              (indices (if (> step 0)
                           (cl-loop for index from (max 0 start) below
                                    (min length stop) by step collect index)
                         (cl-loop for index from (max -1 start) above
                                  (max -1 stop) by (- step) collect index))))
         (cond ((stringp value)
                (nl-llm-jinja--string-byte-slice value indices))
               (t (let ((result
                         (vconcat
                          (mapcar (lambda (index)
                                    (if (vectorp value) (aref value index)
                                      (nth index value)))
                                  indices))))
                    (if (nl-llm-jinja--tuple-p value)
                        (nl-llm-jinja--mark-tuple result)
                      result))))))))
    ('call-value
     (let* ((callee-expression (nth 1 expression))
            (callee (nl-llm-jinja--eval callee-expression vars)))
       (if (nl-llm-jinja--builtin-function-value-p callee)
           (if (nth 2 callee)
               (nl-llm-jinja--eval
                (list 'method (list 'literal (nth 2 callee))
                      (cadr callee) (nth 2 expression)) vars)
             (nl-llm-jinja--eval
              (list 'call (cadr callee) (nth 2 expression)) vars))
         (let ((arguments (nl-llm-jinja--eval-call-arguments
                           (nth 2 expression) vars)))
           (cond
            ((and (consp callee)
                  (memq (car callee)
                        '(nl-llm-jinja-macro nl-llm-jinja-caller)))
             (if (eq (car callee) 'nl-llm-jinja-macro)
                 (nl-llm-jinja--apply-macro
                  callee (nl-llm-jinja--eval-macro-arguments
                          (nth 2 expression) vars) nil vars)
               (nl-llm-jinja--apply-caller callee arguments)))
            ((eq callee nl-llm-jinja--missing)
             (let* ((index-expression
                     (and (eq (car-safe callee-expression) 'index)
                          (nth 2 callee-expression)))
                    (key (and (eq (car-safe index-expression) 'literal)
                              (cadr index-expression)))
                    (hint (if (stringp key) key "object_property")))
               (signal 'error
                       (list (format
                              "Callee is not a function: got Undefined (hint: '%s')"
                              hint)))))
            (t
             (signal 'error
                     (list (format "Callee is not a function: got %s"
                                   (nl-llm-jinja--value-type-name callee))))))))))
    ('call
     (let* ((callee (nl-llm-jinja--lookup (cadr expression) vars))
            (function-name
             (if (nl-llm-jinja--builtin-function-value-p callee)
                 (cadr callee) (cadr expression))))
       (if (and (consp callee)
                (memq (car callee)
                      '(nl-llm-jinja-macro nl-llm-jinja-caller)))
           (if (eq (car callee) 'nl-llm-jinja-macro)
               (nl-llm-jinja--apply-macro
                callee (nl-llm-jinja--eval-macro-arguments
                        (nth 2 expression) vars) nil vars)
             (nl-llm-jinja--apply-caller
              callee (nl-llm-jinja--eval-call-arguments
                      (nth 2 expression) vars)))
         (let ((arguments (nl-llm-jinja--eval-call-arguments
                           (nth 2 expression) vars)))
          (if (and (not (eq callee nl-llm-jinja--missing))
                   (not (nl-llm-jinja--builtin-function-value-p callee)))
              (signal 'error
                      (list (format "Callee is not a function: got %s"
                                    (nl-llm-jinja--value-type-name callee))))
            (pcase function-name
         ("range"
          (unless (<= 1 (length arguments) 3)
            (signal 'error
                    (list (format "Function 'range' expected between 1 and 3 arguments, got %d"
                                  (length arguments)))))
          (if (nl-llm-jinja--keyword-argument-p (car arguments))
              (signal 'error
                      (list "Function 'range' expected value of type St10shared_ptrIN5jinja11value_int_tEE, got KwArg"))
            (unless (integerp (car arguments))
              (nl-llm-jinja--typed-argument-error
               "St10shared_ptrIN5jinja11value_int_tEE" (car arguments) "range")))
          (let* ((start (if (= (length arguments) 1) 0 (car arguments)))
                 (stop-argument (if (= (length arguments) 1)
                                    (car arguments) (cadr arguments)))
                 (stop (if (nl-llm-jinja--keyword-argument-p stop-argument)
                           (error "KwArg is not an int value")
                         (nl-llm-jinja--as-int-argument stop-argument)))
                 (step (if (= (length arguments) 3)
                           (if (nl-llm-jinja--keyword-argument-p
                                (nth 2 arguments))
                               (error "KwArg is not an int value")
                             (nl-llm-jinja--as-int-argument
                              (nth 2 arguments)))
                         1)))
            (when (= step 0)
              (error "range() step argument must not be zero"))
            (vconcat (if (> step 0)
                         (cl-loop for index from start below stop by step collect index)
                       (cl-loop for index from start above stop by (- step) collect index)))))
         ("tojson"
          (unless (<= 1 (length arguments) 5)
            (signal 'error
                    (list (format
                           "Function 'tojson' expected between 1 and 5 arguments, got %d"
                           (length arguments)))))
          (nl-llm-jinja--filter (car arguments) "tojson" (cdr arguments)))
         ((pred nl-llm-jinja--test-function-p)
          (let* ((test-name (substring function-name (length "test_is_")))
                 (raw-arguments (nth 2 expression))
                 (count (length arguments))
                 (first-expression
                  (if (and (member test-name '("callable" "defined"))
                           (eq (car-safe (car raw-arguments)) 'var)
                           (nl-llm-jinja--builtin-function-p
                            (cadr (car raw-arguments))))
                      (car raw-arguments)
                    (list 'literal (car arguments))))
                 (exact-two
                  (member test-name
                          '("eq" "equalto" "ge" "gt" "greaterthan"
                            "lt" "lessthan" "ne"))))
            (cond
             ((equal test-name "escaped")
              (error "NotImplemented: escaped test not implemented"))
             ((equal test-name "filter")
              (error "NotImplemented: filter test not implemented"))
             ((and exact-two (/= count 2))
              (signal 'error
                      (list (format
                             "Function '%s' expected between 2 and 2 arguments, got %d"
                             function-name count))))
             ((and (member test-name '("divisibleby" "in" "sameas"))
                   (< count 2))
              (signal 'error
                      (list (format
                             "Function '%s' expected between 2 and 999 arguments, got %d"
                             function-name count))))
             ((= count 0)
              (signal 'error
                      (list (format
                             "Function '%s' expected between 1 and 999 arguments, got 0"
                             function-name)))))
            (let ((nl-llm-jinja--test-function-name function-name))
              (nl-llm-jinja--eval
               (list 'test test-name first-expression
                     (when (>= count 2)
                       (list 'literal (cadr arguments)))) vars))))
         ("raise_exception"
          (unless (<= 1 (length arguments) 999)
            (signal 'error
                    (list (format "Function 'raise_exception' expected between 1 and 999 arguments, got %d"
                                  (length arguments)))))
          (let ((message (car arguments)))
            (when (nl-llm-jinja--keyword-argument-p message)
              (signal 'error
                      (list "Function 'raise_exception' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got KwArg")))
            (unless (stringp message)
              (nl-llm-jinja--typed-argument-error
               "St10shared_ptrIN5jinja14value_string_tEE"
               message "raise_exception"))
            (error "Jinja Exception: %s" message)))
         ("strftime_now"
          (let ((format-argument (car arguments)))
            (unless arguments
              (signal 'error
                      (list "Function 'strftime_now' expected between 1 and 999 arguments, got 0")))
            (when (nl-llm-jinja--keyword-argument-p format-argument)
              (signal 'error
                      (list "Function 'strftime_now' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got KwArg")))
            (unless (stringp format-argument)
              (nl-llm-jinja--typed-argument-error
               "St10shared_ptrIN5jinja14value_string_tEE"
               format-argument "strftime_now"))
            (let ((formatted (format-time-string
                              (nl-llm-jinja--strftime-format format-argument)
                              (or nl-llm-jinja--render-time (current-time)))))
              (if (or (string-empty-p formatted)
                      (>= (string-bytes formatted) 100))
                  (error "strftime_now: failed to format time")
                formatted))))
         ((or "dict" "namespace")
          (let ((iterable-available nil) (keyword-first nil))
            (dolist (argument arguments)
              (if (nl-llm-jinja--keyword-argument-p argument)
                  (unless iterable-available (setq keyword-first t))
                (if (or iterable-available keyword-first)
                    (error "namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not %s"
                           (nl-llm-jinja--value-type-name argument))
                  (unless (or (hash-table-p argument)
                              (nl-llm-jinja--array-like-p argument)
                              (and (consp argument) (consp (car argument))))
                    (error "namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not %s"
                           (nl-llm-jinja--value-type-name argument)))
                  (setq iterable-available t))))
          (let* ((keywords (cl-remove-if-not
                            (lambda (arg) (and (consp arg)
                                               (stringp (car arg))))
                            arguments))
                 (positionals (cl-remove-if
                               (lambda (arg) (and (consp arg)
                                                  (stringp (car arg))))
                               arguments))
                 (iterable (car positionals))
                 (fields nil)
                 (reverse-fields nil))
            (when (> (length positionals) 1)
              (error "Jinja %s accepts at most one positional argument"
                     function-name))
            (cond
             ((hash-table-p iterable)
              (setq reverse-fields t)
              (maphash (lambda (key item)
                         (nl-llm-jinja--as-string key)
                         (push (cons key item) fields))
                       iterable))
             ((and (consp iterable) (consp (car iterable)))
              (setq fields
                    (mapcar (lambda (pair)
                              (cons (nl-llm-jinja--string (car pair))
                                    (cdr pair))) iterable)))
             ((nl-llm-jinja--array-like-p iterable)
              (setq reverse-fields t)
              (dolist (pair (nl-llm-jinja--array-values iterable))
                (unless (and (or (vectorp pair) (listp pair))
                             (= (length pair) 2))
                  (error "namespace/dict() iterable argument must consist of tuples, not %s"
                         (nl-llm-jinja--value-type-name pair)))
                (let ((key (if (vectorp pair) (aref pair 0) (car pair))))
                  (nl-llm-jinja--as-string key)
                  (push (cons key (if (vectorp pair) (aref pair 1)
                                    (cadr pair)))
                        fields))))
             (positionals
              (error "namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not %s"
                     (nl-llm-jinja--value-type-name iterable))))
            (when reverse-fields (setq fields (nreverse fields)))
            (setq fields
                  (nl-llm-jinja--merge-object-fields
                   (nconc fields keywords)))
            (if (or (equal function-name "namespace")
                    (null fields))
                (let ((table (make-hash-table :test 'equal)))
                  (dolist (field fields)
                    (puthash (car field) (cdr field) table))
                  (when (equal function-name "namespace")
                    (push table nl-llm-jinja--namespace-objects))
                  table)
              fields))))
         (_ (if (eq callee nl-llm-jinja--missing)
                (signal 'error
                        (list (format
                               "Callee is not a function: got Undefined (hint: '%s')"
                               function-name)))
              (error "Unknown Jinja function: %s" function-name)))))))))
    ('method
     (let* ((value (nl-llm-jinja--eval (nth 1 expression) vars))
            (name (nth 2 expression))
            (arguments (nl-llm-jinja--eval-call-arguments
                        (nth 3 expression) vars)))
       (if (not (stringp value))
           (cond
            ((or (hash-table-p value)
                 (and (consp value) (consp (car value))))
             (let ((member (nl-llm-jinja--member value name)))
               (if (and (consp member)
                        (eq (car member) 'nl-llm-jinja-caller))
                   (nl-llm-jinja--apply-caller member arguments)
                 (nl-llm-jinja--mapping-method value name arguments))))
            ((or (nl-llm-jinja--array-like-p value)
                 (and (consp value) (listp value)))
             (pcase name
               ((or "append" "pop")
                (nl-llm-jinja--array-mutation value (nth 1 expression)
                                              name arguments vars))
               ("slice"
                (let ((positional arguments))
                  (when (> (length positional) 3)
                    (signal 'error
                            (list (format "Function 'slice' expected between 1 and 4 arguments, got %d"
                                          (1+ (length positional))))))
                  (when (null positional)
                    (signal 'error
                            (list "Function 'slice' expected between 2 and 999 arguments, got 1")))
                  (let ((keyword
                         (cl-find-if #'nl-llm-jinja--keyword-argument-p
                                     positional)))
                    (when keyword
                      (signal 'error
                              (list "Function 'slice' expected value of type St10shared_ptrIN5jinja11value_int_tEE, got KwArg"))))
                  (unless (= (length positional) 3)
                    (error "Undefined is not an int value"))
                  (let ((fields (mapcar (lambda (item) (list 'literal item))
                                        positional)))
                    (nl-llm-jinja--eval
                     (list 'slice (list 'literal value) fields) vars))))
               ("length" (length (nl-llm-jinja--array-values value)))
               ("list" (vconcat (if (nl-llm-jinja--array-like-p value)
                                    (nl-llm-jinja--array-values value) value)))
               ("first" (if (and (vectorp value) (> (length value) 0))
                            (aref value 0)
                          (if (consp value) (car value)
                            nl-llm-jinja--missing)))
               ("last" (if (and (vectorp value) (> (length value) 0))
                           (aref value (1- (length value)))
                         (if (consp value) (car (last value))
                           nl-llm-jinja--missing)))
               ((or "default" "string" "tojson" "reverse" "sort"
                    "min" "max" "unique" "sum"
                    "join" "map" "select" "reject" "selectattr"
                    "rejectattr")
                (nl-llm-jinja--filter value name arguments))
               (_ (signal 'error
                          (list (format
                                 "Callee is not a function: got Undefined (hint: '%s')"
                                 name))))))
            ((or (integerp value) (floatp value)
                 (memq value '(t :false)))
             (let ((methods
                    (cond
                     ((integerp value)
                      '("default" "abs" "int" "float" "safe" "string" "tojson"))
                     ((floatp value)
                      '("default" "abs" "int" "float" "safe" "string" "tojson"))
                     (t '("default" "int" "float" "safe" "string" "tojson")))))
               (if (member name methods)
                   (nl-llm-jinja--filter value name arguments)
                 (nl-llm-jinja--unknown-method-error name value))))
            ((or (null value) (eq value nl-llm-jinja--missing))
             (let ((methods
                    (if (null value)
                        '("default" "tojson" "string" "safe" "items" "map"
                          "reject" "rejectattr" "select" "selectattr" "unique")
                      '("default" "capitalize" "first" "items" "join" "last"
                        "length" "list" "lower" "map" "max" "min" "reject"
                        "rejectattr" "replace" "reverse" "safe" "select"
                        "selectattr" "sort" "string" "strip" "sum" "title"
                        "truncate" "unique" "upper" "wordcount"))))
               (if (member name methods)
                   (nl-llm-jinja--filter value name arguments)
                 (nl-llm-jinja--unknown-method-error name value))))
            (t (nl-llm-jinja--unknown-method-error name value)))
         (pcase name
         ((or "default" "length")
          (if (equal name "length") (string-bytes value)
            (nl-llm-jinja--filter value name arguments)))
         ((or "int" "float" "string" "safe" "tojson" "indent" "slice"
              "join")
          (nl-llm-jinja--filter value name arguments))
         ((or "upper" "lower" "title" "capitalize")
          (nl-llm-jinja--filter value name arguments))
         ("replace" (nl-llm-jinja--filter value "replace" arguments))
         ((or "strip" "lstrip" "rstrip")
          (nl-llm-jinja--ensure-keywords name arguments '("chars"))
          (unless (<= (1+ (length arguments)) 2)
            (signal 'error
                    (list (format "Function '%s' expected between 1 and 2 arguments, got %d"
                                  name (1+ (length arguments))))))
          (if (equal name "strip")
              (nl-llm-jinja--filter value "trim" arguments)
            (let ((chars (nl-llm-jinja--filter-argument arguments "chars" 0)))
              (when (and chars (not (null chars)) (not (stringp chars)))
                (signal 'error
                        (list (format "%s() argument must be None or str" name))))
              (if (null chars)
                  (nl-llm-jinja--strip-whitespace
                   value (equal name "lstrip") (equal name "rstrip"))
                (let ((characters (string-to-list chars))
                      (start 0) (end (length value)))
                  (when (equal name "lstrip")
                    (while (and (< start end)
                                (memq (aref value start) characters))
                      (setq start (1+ start))))
                  (when (equal name "rstrip")
                    (while (and (> end start)
                                (memq (aref value (1- end)) characters))
                      (setq end (1- end))))
                  (substring value start end))))))
         ("isalnum"
          (nl-llm-jinja--ensure-no-keywords name arguments)
          (unless (null arguments)
            (signal 'error
                    (list (format "Function 'isalnum' expected between 1 and 1 arguments, got %d"
                                  (1+ (length arguments))))))
          (if (and (> (length value) 0)
                   (cl-every (lambda (character)
                               (or (<= ?a character ?z)
                                   (<= ?A character ?Z)
                                   (<= ?0 character ?9)))
                             (string-to-list value)))
              t :false))
         ("startswith"
          (unless (<= 2 (1+ (length arguments)) 999)
            (signal 'error
                    (list (format "Function 'startswith' expected between 2 and 999 arguments, got %d"
                                  (1+ (length arguments))))))
          (let ((prefix (car arguments)))
            (unless (stringp prefix)
              (if (nl-llm-jinja--keyword-argument-p prefix)
                  (error "Function 'startswith' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got KwArg")
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja14value_string_tEE" prefix "startswith")))
            (if (string-prefix-p
                 (encode-coding-string prefix 'utf-8-unix t)
                 (encode-coding-string value 'utf-8-unix t))
                t :false)))
         ("endswith"
          (unless (<= 2 (1+ (length arguments)) 999)
            (signal 'error
                    (list (format "Function 'endswith' expected between 2 and 999 arguments, got %d"
                                  (1+ (length arguments))))))
          (let ((suffix (car arguments)))
            (unless (stringp suffix)
              (if (nl-llm-jinja--keyword-argument-p suffix)
                  (error "Function 'endswith' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got KwArg")
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja14value_string_tEE" suffix "endswith")))
            (if (string-suffix-p
                 (encode-coding-string suffix 'utf-8-unix t)
                 (encode-coding-string value 'utf-8-unix t))
                t :false)))
         ((or "split" "rsplit")
          (unless (<= 1 (1+ (length arguments)) 3)
            (signal 'error
                    (list (format "Function '%s' expected between 1 and 3 arguments, got %d"
                                  name (1+ (length arguments))))))
          (let* ((delimiter-argument (car arguments))
                 (maxsplit-argument (cadr arguments))
                 (delimiter
                  (if arguments
                      (if (nl-llm-jinja--keyword-argument-p delimiter-argument)
                          (error "KwArg is not a string value")
                        (nl-llm-jinja--as-string delimiter-argument))
                    " "))
                 (bytes (encode-coding-string value 'utf-8-unix t))
                 (delimiter-bytes
                  (encode-coding-string delimiter 'utf-8-unix t))
                 (maxsplit -1)
                 (position 0)
                 (splits 0)
                 (parts nil)
                 (case-fold-search nil))
            (when (string-empty-p delimiter)
              (error "empty separator"))
            (when (cdr arguments)
              (setq maxsplit
                    (if (nl-llm-jinja--keyword-argument-p maxsplit-argument)
                        (error "KwArg is not an int value")
                      (nl-llm-jinja--as-int-argument maxsplit-argument))))
            (if (equal name "split")
                (progn
                  (while (and (or (< maxsplit 0) (< splits maxsplit))
                              (string-match (regexp-quote delimiter-bytes)
                                            bytes position))
                    (push (decode-coding-string
                           (substring bytes position (match-beginning 0))
                           'utf-8-unix) parts)
                    (setq position (match-end 0) splits (1+ splits)))
                  (push (decode-coding-string (substring bytes position)
                                              'utf-8-unix) parts)
                  (vconcat (nreverse parts)))
              (let ((remaining bytes) (done nil))
                (while (and (or (< maxsplit 0) (< splits maxsplit))
                            (not done))
                  (let ((search 0) (match-start nil) (match-end nil))
                    (while (string-match (regexp-quote delimiter-bytes)
                                         remaining search)
                      (setq match-start (match-beginning 0)
                            match-end (match-end 0)
                            search (match-end 0)))
                    (if match-start
                        (progn
                          (push (decode-coding-string
                                 (substring remaining match-end) 'utf-8-unix)
                                parts)
                          (setq remaining (substring remaining 0 match-start)
                                splits (1+ splits)))
                      (setq done t))))
                (push (decode-coding-string remaining 'utf-8-unix) parts)
                (vconcat parts)))))
         ("format"
          (let ((position 0) (argument-index 0) (parts nil))
            (while (< position (length value))
              (if (eq (aref value position) ?{)
                  (progn
                    (unless (and (< (1+ position) (length value))
                                 (eq (aref value (1+ position)) ?}))
                      (signal 'error
                              (list "NotImplemented: format() only supports simple '{}' placeholders")))
                    (when (>= argument-index (length arguments))
                      (signal 'error
                              (list (format "Function 'format' expected at least %d arguments, got %d"
                                            (+ argument-index 2)
                                            (1+ (length arguments))))))
                    (let ((argument (nth argument-index arguments)))
                      (when (nl-llm-jinja--keyword-argument-p argument)
                        (error "KwArg is not a string value"))
                      (push (nl-llm-jinja--string argument) parts))
                    (setq position (+ position 2)
                          argument-index (1+ argument-index)))
                (push (char-to-string (aref value position)) parts)
                (setq position (1+ position))))
            (apply #'concat (nreverse parts))))
         (_ (nl-llm-jinja--unknown-method-error name value))))))
    ('kw (cons (cadr expression)
               (nl-llm-jinja--eval (nth 2 expression) vars)))
    ('test
     (let ((value (nl-llm-jinja--eval (nth 2 expression) vars)))
       (if (pcase (cadr expression)
             ("defined"
              (or (not (eq value nl-llm-jinja--missing))
                  (and (eq (car-safe (nth 2 expression)) 'var)
                       (nl-llm-jinja--builtin-function-p
                        (cadr (nth 2 expression))))))
             ("undefined" (eq value nl-llm-jinja--missing))
             ("none" (null value))
             ("callable"
              (or (nl-llm-jinja--builtin-function-value-p value)
                  (and (consp value)
                       (memq (car value)
                             '(nl-llm-jinja-macro nl-llm-jinja-caller)))
                  (and (eq (car-safe (nth 2 expression)) 'var)
                       (nl-llm-jinja--builtin-function-p
                        (cadr (nth 2 expression))))))
             ("test"
              (unless (stringp value)
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja14value_string_tEE" value
                 nl-llm-jinja--test-function-name))
              (member value
                      '("boolean" "callable" "odd" "even" "false"
                        "true" "divisibleby" "string" "integer" "float"
                        "number" "iterable" "sequence" "mapping" "lower"
                        "upper" "none" "defined" "undefined" "eq"
                        "equalto" "sameas" "ge" "gt" "greaterthan" "lt"
                        "lessthan" "ne" "in" "test" "escaped" "filter")))
             ("escaped" (error "NotImplemented: escaped test not implemented"))
             ("filter" (error "NotImplemented: filter test not implemented"))
             ("number" (numberp value))
             ("integer" (integerp value))
             ("float" (floatp value))
             ("boolean" (memq value '(t :false)))
             ("string" (stringp value))
             ("lower"
              (unless (stringp value)
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja14value_string_tEE" value
                 nl-llm-jinja--test-function-name))
              (equal value (nl-llm-jinja--ascii-case value nil)))
             ("upper"
              (unless (stringp value)
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja14value_string_tEE" value
                 nl-llm-jinja--test-function-name))
              (equal value (nl-llm-jinja--ascii-case value t)))
             ("mapping" (or (hash-table-p value)
                            (and (consp value) (consp (car value)))))
             ("sequence" (or (eq value nl-llm-jinja--missing)
                             (stringp value) (nl-llm-jinja--array-like-p value)
                             (hash-table-p value)
                             (and (consp value) (consp (car value)))))
             ("iterable" (or (eq value nl-llm-jinja--missing)
                             (stringp value) (nl-llm-jinja--array-like-p value)
                             (hash-table-p value)
                             (and (listp value) value)))
             ("true" (eq value t))
             ("false" (eq value :false))
             ("odd"
              (unless (integerp value)
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja11value_int_tEE" value
                 nl-llm-jinja--test-function-name))
              (/= (% value 2) 0))
             ("even"
              (unless (integerp value)
                (nl-llm-jinja--typed-argument-error
                 "St10shared_ptrIN5jinja11value_int_tEE" value
                 nl-llm-jinja--test-function-name))
              (= (% value 2) 0))
             ("divisibleby"
              (let ((divisor (nl-llm-jinja--eval (nth 3 expression) vars)))
                (unless (integerp value)
                  (nl-llm-jinja--typed-argument-error
                   "St10shared_ptrIN5jinja11value_int_tEE" value
                   nl-llm-jinja--test-function-name))
                (unless (integerp divisor)
                  (nl-llm-jinja--typed-argument-error
                   "St10shared_ptrIN5jinja11value_int_tEE" divisor
                   nl-llm-jinja--test-function-name))
                (when (= divisor 0)
                  (error "divisibleby: division by zero"))
                (or (= divisor -1) (= (% value divisor) 0))))
             ("equalto"
              (nl-llm-jinja--compare-test
               value (nl-llm-jinja--eval (nth 3 expression) vars) "eq"))
             ("sameas"
              (nl-llm-jinja--sameas-p
               value (nl-llm-jinja--eval (nth 3 expression) vars)))
             ("in"
              (eq (nl-llm-jinja--test-in
                   value (nl-llm-jinja--eval (nth 3 expression) vars))
                  t))
             ((or "eq" "ne" "ge" "gt" "greaterthan" "lt" "lessthan")
              (nl-llm-jinja--compare-test
               value (nl-llm-jinja--eval (nth 3 expression) vars)
               (nth 1 expression))))
           t :false)))
    ('filters
     (let* ((source (nth 1 expression))
            (value (nl-llm-jinja--eval source vars))
            (nl-llm-jinja--undefined-hint
             (and (eq value nl-llm-jinja--missing)
                  (eq (car-safe source) 'var)
                  (mapconcat #'identity (cdr source) "."))))
       (dolist (filter (nth 2 expression))
         (setq value
               (nl-llm-jinja--filter
                value (car filter)
                (nl-llm-jinja--eval-call-arguments
                 (cadr filter) vars))))
       value))
    ('not
     (if (nl-llm-jinja--truthy-p (nl-llm-jinja--eval (cadr expression) vars))
         :false t))
    ('comparison-chain
     (let* ((operands (nth 1 expression))
            (operators (nth 2 expression))
            (left (nl-llm-jinja--eval (car operands) vars))
            (remaining-operands (cdr operands))
            (remaining-operators operators)
            (result t))
       (while (and remaining-operands remaining-operators
                   (nl-llm-jinja--truthy-p result))
         (let ((right (nl-llm-jinja--eval (car remaining-operands) vars)))
           (setq result
                 (nl-llm-jinja--eval
                  (list 'binary (car remaining-operators)
                        (list 'literal left) (list 'literal right)) vars)
                 left right
                 remaining-operands (cdr remaining-operands)
                 remaining-operators (cdr remaining-operators))))
       (if (nl-llm-jinja--truthy-p result) t :false)))
    ('binary
     (let* ((operator (nth 1 expression))
            (left (nl-llm-jinja--eval (nth 2 expression) vars))
            (right (if (equal operator "and")
                       (and (nl-llm-jinja--truthy-p left)
                            (nl-llm-jinja--eval (nth 3 expression) vars))
                     (if (equal operator "or")
                         (if (nl-llm-jinja--truthy-p left) left
                           (nl-llm-jinja--eval (nth 3 expression) vars))
                       (nl-llm-jinja--eval (nth 3 expression) vars)))))
       (unless (member operator '("==" "!=" "and" "or"))
         (let ((undefined (or (eq left nl-llm-jinja--missing)
                              (eq right nl-llm-jinja--missing)))
               (null-value (or (null left) (null right)))
               (string-workaround
                (and (member operator '("+" "~"))
                     (or (stringp left) (stringp right)))))
           (unless (or string-workaround
                       (and (eq right nl-llm-jinja--missing)
                            (member operator '("in" "not in")))
                       (and (not undefined)
                            (member operator '("in" "not in"))
                            (not (null right))))
             (when undefined
               (error "Cannot perform operation %s on undefined values"
                      operator))
             (when null-value
               (error "Cannot perform operation on null values")))))
       (unless (or (member operator '("==" "!=" "and" "or"))
                   (and (member operator '("+" "-" "*" "/" "//" "%" ">" "<" ">=" "<="))
                            (or (and (numberp left) (numberp right))
                            (and (member operator '("+" "~"))
                                 (or (stringp left) (stringp right)))
                            (and (equal operator "+")
                                 (nl-llm-jinja--array-like-p left)
                                 (nl-llm-jinja--array-like-p right))
                            (and (equal operator "*")
                                 (or (and (stringp left) (integerp right))
                                     (and (integerp left) (stringp right))))
                            (and (member operator '(">" "<" ">=" "<="))
                                 (stringp left) (stringp right))))
                   (and (member operator '("in" "not in"))
                        (or (nl-llm-jinja--array-like-p right)
                            (hash-table-p right)
                            (and (consp right) (consp (car right)))
                            (and (stringp left) (stringp right))
                            (and (eq right nl-llm-jinja--missing))))
                   (and (equal operator "~")
                        (or (stringp left) (stringp right))))
         (error "Unknown operator \"%s\" between %s and %s"
                operator (nl-llm-jinja--value-type-name left)
                (nl-llm-jinja--value-type-name right)))
       (cond
        ((equal operator "and") (if right right :false))
        ((equal operator "or") right)
        ((equal operator "==") (if (nl-llm-jinja--value-equal-p left right) t :false))
        ((equal operator "!=") (if (nl-llm-jinja--value-equal-p left right) :false t))
        ((equal operator "~") (concat (nl-llm-jinja--string left)
                                       (nl-llm-jinja--string right)))
        ((and (equal operator "+") (or (stringp left) (stringp right)))
         (concat (nl-llm-jinja--string left) (nl-llm-jinja--string right)))
        ((and (equal operator "+")
              (nl-llm-jinja--array-like-p left)
              (nl-llm-jinja--array-like-p right))
         (vconcat (nl-llm-jinja--array-values left)
                  (nl-llm-jinja--array-values right)))
        ((and (equal operator "*") (stringp left) (integerp right))
         (mapconcat #'identity (make-list (max 0 right) left) ""))
        ((and (equal operator "*") (integerp left) (stringp right))
         (mapconcat #'identity (make-list (max 0 left) right) ""))
        ((equal operator "+")
         (if (or (floatp left) (floatp right))
             (+ (nl-llm-jinja--as-float left)
                (nl-llm-jinja--as-float right))
           (nl-llm-jinja--float-to-int
            (+ (nl-llm-jinja--as-float left)
               (nl-llm-jinja--as-float right)))))
        ((equal operator "-")
         (if (or (floatp left) (floatp right))
             (- (nl-llm-jinja--as-float left)
                (nl-llm-jinja--as-float right))
           (nl-llm-jinja--float-to-int
            (- (nl-llm-jinja--as-float left)
               (nl-llm-jinja--as-float right)))))
        ((equal operator "*")
         (if (or (floatp left) (floatp right))
             (* (nl-llm-jinja--as-float left)
                (nl-llm-jinja--as-float right))
           (nl-llm-jinja--float-to-int
            (* (nl-llm-jinja--as-float left)
               (nl-llm-jinja--as-float right)))))
        ((equal operator "/")
         (/ (nl-llm-jinja--as-float left)
            (nl-llm-jinja--as-float right)))
        ((equal operator "//")
         (when (and (integerp left) (integerp right) (= right 0))
           (error "integer division by zero"))
         (if (and (integerp left) (integerp right)
                  (= left -9223372036854775808) (= right -1))
             -9223372036854775808
           (if (and (numberp left) (numberp right)
                  (or (floatp left) (floatp right)) (= right 0))
             (/ (nl-llm-jinja--as-float left)
                (nl-llm-jinja--as-float right))
           (if (and (numberp left) (numberp right)
                    (or (floatp left) (floatp right)))
               (floor (nl-llm-jinja--as-float left)
                      (nl-llm-jinja--as-float right))
             (floor left right)))))
        ((and (equal operator "%") (or (floatp left) (floatp right)))
         (if (= right 0)
             (/ 0.0 0.0)
           (let* ((left-number (nl-llm-jinja--as-float left))
                  (right-number (nl-llm-jinja--as-float right))
                  (remainder
                   (- left-number
                      (* right-number
                         (floor (/ left-number right-number))))))
             (if (= remainder 0)
                 (if (< right-number 0) -0.0 0.0)
               remainder))))
        ((equal operator "%")
         (when (= right 0) (error "integer modulo by zero"))
         (if (= right -1)
             0
           (let ((remainder (% left right)))
             (if (and (/= remainder 0)
                      (not (eq (< remainder 0) (< right 0))))
                 (+ remainder right)
               remainder))))
        ((and (stringp left) (stringp right) (equal operator ">"))
         (if (string< right left) t :false))
        ((and (stringp left) (stringp right) (equal operator "<"))
         (if (string< left right) t :false))
        ((and (stringp left) (stringp right) (equal operator ">="))
         (if (not (string< left right)) t :false))
        ((and (stringp left) (stringp right) (equal operator "<="))
         (if (not (string< right left)) t :false))
        ((equal operator ">")
         (if (> (nl-llm-jinja--as-float left)
                (nl-llm-jinja--as-float right)) t :false))
        ((equal operator "<")
         (if (< (nl-llm-jinja--as-float left)
                (nl-llm-jinja--as-float right)) t :false))
        ((equal operator ">=")
         (if (>= (nl-llm-jinja--as-float left)
                 (nl-llm-jinja--as-float right)) t :false))
        ((equal operator "<=")
         (if (<= (nl-llm-jinja--as-float left)
                 (nl-llm-jinja--as-float right)) t :false))
        ((or (equal operator "in") (equal operator "not in"))
         (let ((found (cond ((stringp right)
                            (and (stringp left)
                                 (let ((needle
                                        (encode-coding-string
                                         left 'utf-8-unix t))
                                       (haystack
                                        (encode-coding-string
                                         right 'utf-8-unix t)))
                                   (string-match-p
                                    (regexp-quote needle) haystack))))
                           ((nl-llm-jinja--array-like-p right)
                            (cl-some (lambda (item)
                                       (nl-llm-jinja--value-equal-p left item))
                                     (nl-llm-jinja--array-values right)))
                           ((hash-table-p right)
                            (nl-llm-jinja--object-has-key-p right left))
                           ((and (consp right) (consp (car right)))
                            (cl-some (lambda (pair)
                                       (nl-llm-jinja--key-equal-p left (car pair)))
                                     right))
                           ((listp right)
                            (cl-some (lambda (item)
                                       (nl-llm-jinja--value-equal-p left item))
                                     right))
                           (t nil))))
           (if (if (equal operator "in") found (not found)) t :false)))
        (t (error "Unsupported Jinja operator: %s" operator)))))
    (_ nl-llm-jinja--missing)))

(defun nl-llm-jinja--truthy-p (value)
  "Return Jinja truthiness for VALUE."
  (not (or (null value) (eq value :false) (eq value nl-llm-jinja--missing)
           (eq value nl-llm-jinja--empty-tuple)
           (and (nl-llm-jinja--array-like-p value)
                (= (length (nl-llm-jinja--array-values value)) 0))
           (and (numberp value) (= value 0))
           (and (stringp value) (string-empty-p value))
           (and (or (listp value) (vectorp value))
                (= (length value) 0)))))

(defun nl-llm-jinja--numeric-value-p (value)
  "Return non-nil when VALUE participates in Jinja numeric equality."
  (or (numberp value) (eq value t) (eq value :false)))

(defun nl-llm-jinja--float-to-int (value)
  "Convert numeric VALUE to the saturated int64 result used by b13726."
  (cond ((isnan value) 0)
        ((>= value 9223372036854775808.0) 9223372036854775807)
        ((<= value -9223372036854775808.0) -9223372036854775808)
        (t (truncate value))))

(defun nl-llm-jinja--as-float (value)
  "Return VALUE using b13726's integer-to-double conversion behavior."
  (if (integerp value)
      (let ((number (float value)))
        (if (= (nl-llm-jinja--float-to-int number) value)
            number
          (if (< value 0) (/ -1.0 0.0) (/ 1.0 0.0))))
    value))

(defun nl-llm-jinja--numeric-value (value)
  "Return VALUE as the number used by Jinja equality."
  (cond ((eq value t) 1) ((eq value :false) 0) (t value)))

(defun nl-llm-jinja--key-equal-p (left right)
  "Compare mapping keys LEFT and RIGHT with Jinja key semantics."
  (if (or (and (stringp left) (symbolp right))
          (and (symbolp left) left (stringp right)))
      (equal (if (symbolp left) (symbol-name left) left)
             (if (and (symbolp right) right) (symbol-name right) right))
    (nl-llm-jinja--value-equal-p left right)))

(defun nl-llm-jinja--value-equal-p (left right)
  "Compare LEFT and RIGHT with b13726 Jinja value equality."
  (cond
   ((and (nl-llm-jinja--numeric-value-p left)
         (nl-llm-jinja--numeric-value-p right))
    (= (nl-llm-jinja--numeric-value left)
       (nl-llm-jinja--numeric-value right)))
   ((and (stringp left) (stringp right)) (equal left right))
   ((or (eq left nl-llm-jinja--missing)
        (eq right nl-llm-jinja--missing))
    (and (eq left nl-llm-jinja--missing)
         (eq right nl-llm-jinja--missing)))
   ((or (null left) (null right)) (and (null left) (null right)))
   ((and (nl-llm-jinja--array-like-p left)
         (nl-llm-jinja--array-like-p right)
         (not (nl-llm-jinja--tuple-p left))
         (not (nl-llm-jinja--tuple-p right)))
    (and (= (length (nl-llm-jinja--array-values left))
            (length (nl-llm-jinja--array-values right)))
         (cl-every #'identity
                   (cl-mapcar #'nl-llm-jinja--value-equal-p
                              (nl-llm-jinja--array-values left)
                              (nl-llm-jinja--array-values right)))))
   ((and (vectorp left) (vectorp right)
         (not (stringp left)) (not (stringp right)))
    (and (eq (nl-llm-jinja--tuple-p left)
             (nl-llm-jinja--tuple-p right))
         (= (length left) (length right))
         (let ((index 0) (same t))
           (while (and same (< index (length left)))
             (setq same
                   (nl-llm-jinja--value-equal-p
                    (aref left index) (aref right index))
                   index (1+ index)))
           same)))
   ((and (hash-table-p left) (hash-table-p right))
    (and (= (hash-table-count left) (hash-table-count right))
         (let ((same t))
           (maphash
            (lambda (key value)
              (let ((other (gethash key right nl-llm-jinja--missing)))
                (unless (and (not (eq other nl-llm-jinja--missing))
                             (nl-llm-jinja--value-equal-p value other))
                  (setq same nil))))
            left)
           same)))
   ((and (consp left) (consp right)
         (consp (car left)) (consp (car right)))
    (and (= (length left) (length right))
         (let ((a left) (b right) (same t))
           (while (and same a b)
             (setq same
                   (and (nl-llm-jinja--value-equal-p (caar a) (caar b))
                        (nl-llm-jinja--value-equal-p (cdar a) (cdar b)))
                   a (cdr a) b (cdr b)))
           same)))
   (t (equal left right))))

(defun nl-llm-jinja--sameas-p (left right)
  "Return whether LEFT and RIGHT meet b13726 `sameas' identity rules."
  (cond
   ((or (eq left nl-llm-jinja--missing)
        (eq right nl-llm-jinja--missing)) nil)
   ((or (null left) (null right)) (and (null left) (null right)))
   ((or (eq left t) (eq left :false) (eq right t) (eq right :false))
    (and (memq left '(t :false)) (memq right '(t :false)) (eq left right)))
   ((and (integerp left) (integerp right))
    (and (>= left -5) (<= left 256) (= left right)))
   (t (eq left right))))

(defun nl-llm-jinja--compare-test (left right operator)
  "Apply b13726 comparison test OPERATOR to LEFT and RIGHT."
  (let* ((string-number-p
          (or (and (stringp left) (numberp right))
              (and (numberp left) (stringp right))))
         (left-string (nl-llm-jinja--string left))
         (right-string (nl-llm-jinja--string right)))
    (cond
     ((member operator '("eq" "equalto" "ne"))
      (let ((equal-p (if string-number-p
                         (equal left-string right-string)
                       (nl-llm-jinja--value-equal-p left right))))
        (if (equal operator "eq") equal-p (not equal-p))))
     ((and (numberp left) (numberp right))
      (cond ((equal operator "ge") (>= left right))
            ((member operator '("gt" "greaterthan")) (> left right))
            (t (< left right))))
     ((and (or (stringp left) (and (numberp left) (stringp right)))
           (or (stringp right) (and (numberp right) (stringp left))))
      (cond ((equal operator "ge") (not (string< left-string right-string)))
            ((member operator '("gt" "greaterthan"))
             (string< right-string left-string))
            (t (string< left-string right-string))))
     (t nil))))

(defun nl-llm-jinja--as-bool (value)
  "Return VALUE's b13726 `as_bool' result, or its type error."
  (cond ((or (eq value nl-llm-jinja--missing) (null value)
             (eq value :false)) nil)
        ((eq value t) t)
        ((numberp value) (not (= value 0)))
        ((stringp value) (not (string-empty-p value)))
        ((hash-table-p value) (> (hash-table-count value) 0))
        ((nl-llm-jinja--array-like-p value)
         (> (length (nl-llm-jinja--array-values value)) 0))
        ((and (consp value) (consp (car value))) t)
        ((listp value) (not (null value)))
        (t (error "%s is not a bool value"
                  (nl-llm-jinja--value-type-name value)))))

(defun nl-llm-jinja--value-type-name (value)
  "Return the b13726 type label for VALUE."
  (cond ((eq value nl-llm-jinja--missing) "Undefined")
        ((or (eq value t) (eq value :false)) "Boolean")
        ((null value) "None")
         ((nl-llm-jinja--builtin-function-value-p value) "Function")
        ((integerp value) "Integer")
        ((floatp value) "Float")
        ((stringp value) "String")
        ((nl-llm-jinja--keyword-argument-p value) "KwArg")
        ((hash-table-p value) "Object")
        ((nl-llm-jinja--tuple-p value) "Tuple")
        ((nl-llm-jinja--array-like-p value) "Array")
        ((vectorp value) "Array")
        ((and (consp value) (consp (car value))) "Object")
        ((listp value) "Array")
        (t "Undefined")))

(defun nl-llm-jinja--argument-value-type-name (value)
  "Return VALUE's type label with its undefined lookup hint when present."
  (if (and (eq value nl-llm-jinja--missing)
           nl-llm-jinja--undefined-hint)
      (format "Undefined (hint: '%s')" nl-llm-jinja--undefined-hint)
    (nl-llm-jinja--value-type-name value)))

(defun nl-llm-jinja--typed-argument-error (type value &optional function)
  "Signal the reference's type error for expected TYPE and VALUE."
  (signal 'error
          (list (format "Function %s expected value of type %s, got %s"
                        (if function (concat "'" function "'") "''")
                        type (nl-llm-jinja--value-type-name value)))))

(defun nl-llm-jinja--bind (vars name value)
  "Return a context like VARS with NAME bound to VALUE."
  (cond
   ((hash-table-p vars)
    (puthash name value vars)
    vars)
   ((and (listp vars) (keywordp (car-safe vars)))
    (let ((copy (copy-sequence vars)))
      (plist-put copy (intern (concat ":" name)) value)))
   (t (cons (cons name value) vars))))

(defun nl-llm-jinja--set-member (object path value)
  "Return OBJECT with nested PATH assigned VALUE."
  (if (null path)
      value
    (let* ((key (car path))
           (old (nl-llm-jinja--member object key))
           (updated (nl-llm-jinja--set-member
                     (if (eq old nl-llm-jinja--missing) nil old)
                     (cdr path) value)))
      (cond
       ((hash-table-p object)
        (puthash key updated object)
        object)
       ((listp object)
        (let* ((copy (copy-tree object))
               (pair (assoc-string key copy)))
          (if pair (setcdr pair updated)
            (push (cons key updated) copy))
          copy))
       ((and (vectorp object) (not (stringp object))
             (not (nl-llm-jinja--tuple-p object))
             (or (integerp key) (eq key t) (eq key :false)))
        (let* ((index (cond ((eq key t) 1) ((eq key :false) 0) (t key)))
               (index (if (< index 0) (+ (length object) index) index)))
          (unless (and (>= index 0) (< index (length object)))
            (signal 'error
                    (list (format "Index %d out of bounds for array of size %d"
                                  index (length object)))))
          (let ((copy (copy-sequence object)))
            (aset copy index updated)
            copy)))
       (t (list (cons key updated)))))))

(defun nl-llm-jinja--hash-keys (table)
  "Return the keys of hash TABLE in iteration order."
  (let (keys)
    (maphash (lambda (key _value) (push key keys)) table)
    (nreverse keys)))

(defun nl-llm-jinja--store-binding (vars name value)
  "Store VALUE into existing NAME binding in VARS."
  (cond
   ((hash-table-p vars) (puthash name value vars))
   ((and (listp vars) (keywordp (car-safe vars)))
    (let ((cell (memq (intern (concat ":" name)) vars)))
      (when cell (setcar (cdr cell) value))))
   ((listp vars)
    (let ((pair (assoc-string name vars)))
      (when pair (setcdr pair value)))))
  value)

(defun nl-llm-jinja--store-array-aliases (vars old new)
  "Replace references to OLD reachable from mutable values in VARS."
  (let ((seen (make-hash-table :test 'eq))
        ;; Non-empty vectors have ordinary identity.  Empty Jinja literals
        ;; have unique internal symbols, so they can be followed deeply too.
        (walk-deep (or (nl-llm-jinja--empty-array-p old)
                       (and (vectorp old) (> (length old) 0)))))
    (cl-labels
        ((alist-like-p (container)
           (let ((tail container) (result t))
             (while (consp tail)
               (unless (and (consp (car tail))
                            (or (stringp (caar tail))
                                (symbolp (caar tail))))
                 (setq result nil))
               (setq tail (cdr tail)))
             (and result (null tail) (consp container))))
         (replace-in-container (container)
           (when (and (or (hash-table-p container)
                          (and (vectorp container) (not (stringp container))
                               (not (nl-llm-jinja--tuple-p container)))
                          (alist-like-p container))
                      (not (gethash container seen)))
             (puthash container t seen)
             (cond
              ((hash-table-p container)
               (maphash
                (lambda (key item)
                  (if (eq item old)
                      (puthash key new container)
                    (when walk-deep (replace-in-container item))))
                container))
              ((and (vectorp container) (not (stringp container))
                    (not (nl-llm-jinja--tuple-p container)))
               (dotimes (index (length container))
                 (let ((item (aref container index)))
                   (if (eq item old)
                       (aset container index new)
                     (when walk-deep (replace-in-container item))))))
              ((alist-like-p container)
               (dolist (field container)
                 (let ((item (cdr field)))
                   (if (eq item old)
                       (setcdr field new)
                     (when walk-deep (replace-in-container item))))))))))
      (cond
       ((hash-table-p vars)
        (maphash (lambda (key value)
                   (if (eq value old)
                       (puthash key new vars)
                     (replace-in-container value)))
                 vars))
       ((and (listp vars) (keywordp (car-safe vars)))
        (let ((tail vars))
          (while tail
            (let ((value (cadr tail)))
              (if (eq value old)
                  (setcar (cdr tail) new)
                (replace-in-container value)))
            (setq tail (cddr tail)))))
       ((listp vars)
        (dolist (pair vars)
          (when (consp pair)
            (if (eq (cdr pair) old)
                (setcdr pair new)
              (replace-in-container (cdr pair))))))))
    new))

(defun nl-llm-jinja--object-expression-path (expression vars)
  "Return the root and keys for assignable object EXPRESSION in VARS."
  (pcase (car-safe expression)
    ('var (cdr expression))
    ('member
     (let ((path (nl-llm-jinja--object-expression-path
                  (nth 1 expression) vars)))
       (and path (append path (list (nth 2 expression))))))
    ('index
     (let ((path (nl-llm-jinja--object-expression-path
                  (nth 1 expression) vars)))
       (and path
            (append path
                    (list (nl-llm-jinja--eval (nth 2 expression) vars))))))
    (_ nil)))

(defun nl-llm-jinja--store-object-value (vars object-expression value)
  "Store updated VALUE through assignable OBJECT-EXPRESSION in VARS."
  (let ((path (nl-llm-jinja--object-expression-path object-expression vars)))
    (when path
      (let* ((root-name (car path))
             (root (nl-llm-jinja--lookup root-name vars))
             (updated (if (cdr path)
                          (nl-llm-jinja--set-member root (cdr path) value)
                        value)))
        (nl-llm-jinja--store-binding vars root-name updated)))))

(defun nl-llm-jinja--array-mutation (array object-expression name arguments vars)
  "Apply mutating array method NAME to ARRAY at OBJECT-EXPRESSION."
  (unless (nl-llm-jinja--array-like-p array)
    (error "Jinja %s requires an array" name))
  (pcase name
    ("append"
     (unless arguments
       (signal 'error
               (list "Function 'append' expected between 2 and 999 arguments, got 1")))
    (when (nl-llm-jinja--tuple-p array)
      (signal 'error (list "Attempting to modify immutable type")))
     (let ((updated (vconcat (nl-llm-jinja--array-values array)
                             (vector (car arguments)))))
       (nl-llm-jinja--store-array-aliases vars array updated)
       (nl-llm-jinja--store-object-value vars object-expression updated)
       updated))
    ("pop"
     (when (> (length arguments) 1)
       (signal 'error
               (list (format "Function 'pop' expected between 1 and 2 arguments, got %d"
                             (1+ (length arguments))))))
     (when (and arguments (nl-llm-jinja--keyword-argument-p (car arguments)))
       (signal 'error
               (list "KwArg is not an int value")))
     (let* ((index (if arguments
                         (nl-llm-jinja--as-int-argument (car arguments))
                       -1))
              (items (nl-llm-jinja--array-values array))
              (index (if (< index 0) (+ (length items) index) index)))
         (when (nl-llm-jinja--tuple-p array)
           (signal 'error (list "Attempting to modify immutable type")))
         (unless (and (integerp index) (>= index 0) (< index (length items)))
           (signal 'error
                   (list (format "Index %d out of bounds for array of size %d"
                                 index (length items)))))
         (let ((item (nth index items))
               (updated (vconcat (cl-subseq items 0 index)
                                 (cl-subseq items (1+ index)))))
           (nl-llm-jinja--store-array-aliases vars array updated)
           (nl-llm-jinja--store-object-value vars object-expression updated)
           item)))
    (_ (error "Unknown Jinja array mutation: %s" name))))

(defun nl-llm-jinja--mapping-method (mapping name arguments)
  "Apply object method NAME to MAPPING using ARGUMENTS."
  (let* ((pairs (if (hash-table-p mapping)
                    (let (result)
                      (maphash (lambda (key value)
                                 (push (cons key value) result)) mapping)
                      (nreverse result))
                  mapping))
         (case-keyword (assoc-string "case_sensitive" arguments))
         (by-keyword (assoc-string "by" arguments))
         (reverse-keyword (assoc-string "reverse" arguments))
         (case-sensitive
          (nl-llm-jinja--truthy-p
           (if case-keyword (cdr case-keyword)
             (if (nl-llm-jinja--raw-positional-argument-p arguments 0)
                 (car arguments) nl-llm-jinja--missing))))
         (by (if by-keyword (cdr by-keyword)
               (if (nl-llm-jinja--raw-positional-argument-p arguments 1)
                   (cadr arguments) nl-llm-jinja--missing)))
         (reverse
          (nl-llm-jinja--truthy-p
           (if reverse-keyword (cdr reverse-keyword)
             (if (nl-llm-jinja--raw-positional-argument-p arguments 2)
                 (nth 2 arguments) nl-llm-jinja--missing)))))
    (pcase name
      ((or "keys" "list" "items" "values")
       (nl-llm-jinja--filter mapping name arguments))
      ("length" (length pairs))
      ("get"
       (unless (<= 1 (length arguments) 2)
         (signal 'error
                 (list (format "Function 'get' expected between 2 and 3 arguments, got %d"
                               (1+ (length arguments))))))
       (let ((key (car arguments))
             (default (if (> (length arguments) 1) (cadr arguments) nil)))
         (unless (stringp key)
           (signal 'error (list "get: second argument must be a string (key)")))
         (let ((pair (assoc-string key pairs)))
           (if pair (cdr pair) default))))
      ("string" (nl-llm-jinja--object-string pairs))
      ("tojson" (nl-llm-jinja--filter mapping name arguments))
      ("join" (error "NotImplemented: object join not implemented"))
      ("dictsort"
       (let ((index (if (equal by "value") 1 0)))
         (vconcat
          (mapcar (lambda (pair) (vector (car pair) (cdr pair)))
                  (cl-stable-sort
                   (copy-sequence pairs)
                   (lambda (left right)
                     (let ((a (if (= index 0) (car left) (cdr left)))
                           (b (if (= index 0) (car right) (cdr right))))
                       (when (and (stringp a) (stringp b) (not case-sensitive))
                         (setq a (nl-llm-jinja--ascii-case a nil)
                               b (nl-llm-jinja--ascii-case b nil)))
                       (if reverse
                           (nl-llm-jinja--value-less-p b a)
                         (nl-llm-jinja--value-less-p a b)))))))))
      (_ (nl-llm-jinja--unknown-method-error name mapping)))))

(defun nl-llm-jinja--object-string (pairs)
  "Return the b13726 string representation for mapping PAIRS."
  (concat "{"
          (mapconcat (lambda (pair)
                       (concat "'" (nl-llm-jinja--string (car pair)) "': "
                               (nl-llm-jinja--value-repr (cdr pair))))
                     pairs ", ")
          "}"))

(defun nl-llm-jinja--value-repr (value)
  "Return the b13726 representation of VALUE inside an object string."
  (cond ((stringp value) (concat "'" value "'"))
        ((eq value t) "True")
        ((eq value :false) "False")
        ((null value) "None")
        ((floatp value) (nl-llm-jinja--float-string value))
        ((numberp value) (number-to-string value))
        (t (nl-llm-jinja--string value))))

(defun nl-llm-jinja--value-less-p (left right)
  "Return whether LEFT sorts before RIGHT as a Jinja value."
  (cond ((and (numberp left) (numberp right)) (< left right))
        ((and (stringp left) (stringp right)) (string< left right))
        (t (error "Jinja object dictsort values are not comparable"))))

(defun nl-llm-jinja--value-sort-less-p (left right)
  "Return b13726 `value_compare' less-than semantics for sort keys."
  (cond ((and (numberp left) (numberp right)) (< left right))
        ((and (memq left '(t :false)) (memq right '(t :false)))
         (signal 'error (list "Unsupported comparison operator for bool type")))
        ((and (or (stringp left) (numberp left))
              (or (stringp right) (numberp right)))
         (string< (nl-llm-jinja--string left) (nl-llm-jinja--string right)))
        (t nil)))

(defun nl-llm-jinja--unique-bucket-keys (value)
  "Return hash keys covering b13726 equality classes for VALUE."
  (cond
   ((numberp value)
    (let ((number (nl-llm-jinja--as-float value)))
      (append (unless (isnan number)
                (list (list :unique-number
                            (if (= number 0.0) 0.0 number))))
              (list (list :unique-string
                          (nl-llm-jinja--string value))))))
   ((stringp value) (list (list :unique-string value)))
   ((eq value t) '((:unique-number 1.0)))
   ((eq value :false) '((:unique-number 0.0)))
   ((null value) '((:unique-none)))
   ((eq value nl-llm-jinja--missing) '((:unique-undefined)))
   (t (list (list :unique-composite
                  (nl-llm-jinja--unique-deep-key value))))))

(defun nl-llm-jinja--unique-deep-key (value)
  "Return a structural hash key for composite VALUE."
  (cond
   ((numberp value)
    (let ((number (nl-llm-jinja--as-float value)))
      (list :number (if (= number 0.0) 0.0 number))))
   ((stringp value) (list :string value))
   ((eq value t) '(:number 1.0))
   ((eq value :false) '(:number 0.0))
   ((null value) '(:none))
   ((eq value nl-llm-jinja--missing) '(:undefined))
   ((nl-llm-jinja--tuple-p value)
    (cons :tuple (mapcar #'nl-llm-jinja--unique-deep-key
                         (nl-llm-jinja--array-values value))))
   ((nl-llm-jinja--array-like-p value)
    (cons :array (mapcar #'nl-llm-jinja--unique-deep-key
                         (nl-llm-jinja--array-values value))))
   ((hash-table-p value)
    (let (pairs)
      (maphash (lambda (key item)
                 (push (cons (nl-llm-jinja--unique-deep-key key)
                             (nl-llm-jinja--unique-deep-key item)) pairs))
               value)
      (list :object
            (sort pairs (lambda (left right)
                          (string< (prin1-to-string (car left))
                                   (prin1-to-string (car right))))))))
   ((and (consp value) (consp (car value)))
    (list :object
          (sort (mapcar (lambda (pair)
                          (cons (nl-llm-jinja--unique-deep-key (car pair))
                                (nl-llm-jinja--unique-deep-key (cdr pair))))
                        value)
                (lambda (left right)
                  (string< (prin1-to-string (car left))
                           (prin1-to-string (car right)))))))
   ((consp value)
    (cons :array (mapcar #'nl-llm-jinja--unique-deep-key value)))
   (t (list :other (nl-llm-jinja--value-type-name value) value))))

(defun nl-llm-jinja--bind-loop-target (vars target item)
  "Bind loop TARGET to ITEM in VARS, unpacking multiple names."
  (when (hash-table-p vars)
    (setq vars (copy-hash-table vars)))
  (if (stringp target)
      (nl-llm-jinja--bind vars target item)
    (let ((values (cond ((vectorp item) (append item nil))
                        ((listp item) item)
                        (t (error "Jinja loop target requires an iterable item"))))
          (result vars))
      (cl-loop for name in target
               for index from 0
               do (setq result
                        (nl-llm-jinja--bind
                         result name (if (< index (length values))
                                         (nth index values)
                                       nl-llm-jinja--missing))))
      result)))

(defun nl-llm-jinja--render-nodes (nodes vars)
  "Render compiled NODES in VARS."
  (mapconcat
   (lambda (node)
     (if nl-llm-jinja--loop-control
         ""
       (pcase (car node)
       ('text (cdr node))
       ((or 'var 'literal 'index 'member 'unary 'conditional 'select 'filters 'binary 'comparison-chain 'not 'test 'call 'call-value 'method
            'list 'mapping 'tuple 'slice)
        (nl-llm-jinja--display (nl-llm-jinja--eval node vars)))
       ('if
        (let ((output
               (nl-llm-jinja--render-nodes
                (if (nl-llm-jinja--truthy-p
                     (nl-llm-jinja--eval (nth 1 node) vars))
                    (nth 2 node) (nth 3 node)) vars)))
          (if nl-llm-jinja--loop-control "" output)))
       ('filter-block
        (let* ((spec (nth 1 node))
               (arguments (nl-llm-jinja--eval-call-arguments
                           (cadr spec) vars))
               (body (nl-llm-jinja--render-nodes (nth 2 node) vars)))
          (nl-llm-jinja--string
           (nl-llm-jinja--filter body (car spec) arguments))))
       ('macro
        (setq vars
              (nl-llm-jinja--bind
               vars (nth 1 node)
               (list 'nl-llm-jinja-macro (nth 1 node) (nth 2 node)
                     (nth 3 node) vars)))
        "")
       ('call-block
        (let ((macro (nl-llm-jinja--lookup (nth 1 node) vars))
              (caller (list 'nl-llm-jinja-caller
                            (nth 3 node) (nth 4 node) vars)))
          (unless (and (consp macro)
                       (eq (car macro) 'nl-llm-jinja-macro))
            (error "Jinja call target is not a macro: %s" (nth 1 node)))
          (nl-llm-jinja--apply-macro
           macro (nl-llm-jinja--eval-macro-arguments (nth 2 node) vars)
           caller vars)))
       ('break
        (unless (> nl-llm-jinja--loop-depth 0)
          (error "Jinja break outside loop"))
        (setq nl-llm-jinja--loop-control 'break)
        "")
       ('continue
        (unless (> nl-llm-jinja--loop-depth 0)
          (error "Jinja continue outside loop"))
        (setq nl-llm-jinja--loop-control 'continue)
        "")
       ('set
        (let* ((path (nth 1 node))
               (value (nl-llm-jinja--eval (nth 2 node) vars)))
          (if (eq (car-safe path) 'unpack-target)
              (setq vars
                    (nl-llm-jinja--bind-loop-target
                     vars (cdr path) value))
            (if (cdr path)
              (let ((root (nl-llm-jinja--lookup (car path) vars)))
                (setq vars
                      (nl-llm-jinja--bind
                       vars (car path)
                       (nl-llm-jinja--set-member root (cdr path) value))))
              (setq vars (nl-llm-jinja--bind vars (car path) value)))))
        "")
       ('set-block
        (let* ((path (nth 1 node))
               (value (nl-llm-jinja--render-nodes (nth 2 node) vars)))
          (if (cdr path)
              (let ((root (nl-llm-jinja--lookup (car path) vars)))
                (setq vars
                      (nl-llm-jinja--bind
                       vars (car path)
                       (nl-llm-jinja--set-member root (cdr path) value))))
            (setq vars (nl-llm-jinja--bind vars (car path) value))))
        "")
       ('for
        (let* ((items (nl-llm-jinja--eval (nth 2 node) vars))
               (source-sequence
               (cond ((stringp items)
                       (nl-llm-jinja--string-byte-elements items))
                      ((hash-table-p items) (nl-llm-jinja--hash-keys items))
                      ((and (consp items) (consp (car items)))
                       (mapcar #'car items))
                      ((listp items) items)
                      ((vectorp items) (append items nil))
                      (t nil)))
               (filter-expression (nth 5 node))
               (sequence
                (if filter-expression
                    (cl-loop for item in source-sequence
                             for local = (nl-llm-jinja--bind-loop-target vars (nth 1 node) item)
                             when (nl-llm-jinja--truthy-p
                                   (nl-llm-jinja--eval filter-expression local))
                             collect item)
                  source-sequence)))
          (if (null sequence)
              (nl-llm-jinja--render-nodes (nth 4 node) vars)
            (let ((length (length sequence)) (index 0) (parts nil))
              (catch 'nl-llm-jinja--loop-break
                (dolist (item sequence)
                  (let* ((loop-info
                          `(("index" . ,(1+ index))
                            ("index0" . ,index)
                            ("first" . ,(if (= index 0) t :false))
                            ("last" . ,(if (= index (1- length)) t :false))
                            ("length" . ,length)
                            ("revindex" . ,(- length index))
                            ("revindex0" . ,(- length index 1))
                            ("previtem" . ,(if (= index 0)
                                               nl-llm-jinja--missing
                                             (nth (1- index) sequence)))
                            ("nextitem" . ,(if (= index (1- length))
                                               nl-llm-jinja--missing
                                             (nth (1+ index) sequence)))) )
                         (local (nl-llm-jinja--bind-loop-target
                                 vars (nth 1 node) item))
                         (nl-llm-jinja--loop-control nil)
                         (nl-llm-jinja--loop-depth (1+ nl-llm-jinja--loop-depth))
                         (output
                          (nl-llm-jinja--render-nodes
                           (nth 3 node)
                           (nl-llm-jinja--bind local "loop" loop-info))))
                    (push output parts)
                    (when (eq nl-llm-jinja--loop-control 'break)
                      (throw 'nl-llm-jinja--loop-break nil)))
                  (setq index (1+ index))))
              (mapconcat #'identity (nreverse parts) "")))))
       (_ (error "Invalid compiled Jinja node")))))
   nodes ""))

(defun nl-llm-jinja--as-string (value)
  "Return b13726's `as_string' result for VALUE, or its type error."
  (if (eq value nl-llm-jinja--missing)
      (error "%s is not a string value"
             (if nl-llm-jinja--undefined-hint
                 (format "Undefined (hint: '%s')"
                         nl-llm-jinja--undefined-hint)
               "Undefined"))
    (if (null value) "None" (nl-llm-jinja--string value))))

(defun nl-llm-jinja--string (value)
  "Return Jinja's display string for VALUE in the supported scalar subset."
  (cond ((eq value nl-llm-jinja--missing) "")
        ((nl-llm-jinja--keyword-argument-p value) "")
        ((eq value t) "True")
        ((eq value :false) "False")
        ((null value) "")
        ((stringp value) value)
        ((floatp value) (nl-llm-jinja--float-string value))
        ((numberp value) (number-to-string value))
        ((or (hash-table-p value)
             (and (consp value) (consp (car value)))
             (nl-llm-jinja--array-like-p value)
             (nl-llm-jinja--tuple-p value)
             (vectorp value)
             (consp value))
         (nl-llm-jinja--repr value))
        (t (format "%s" value))))

(defun nl-llm-jinja--repr (value)
  "Return b13726's Python-style representation of composite VALUE."
  (cond
   ((stringp value)
    (if (string-match-p "'" value)
        (nl-llm-jinja--json-string value nil)
      (concat "'" value "'")))
   ((hash-table-p value)
    (let ((keys (nl-llm-jinja--hash-keys value)))
      (concat "{"
              (mapconcat
               (lambda (key)
                 (concat (nl-llm-jinja--repr key) ": "
                         (nl-llm-jinja--repr (gethash key value))))
               keys ", ") "}")))
   ((and (consp value) (consp (car value)))
    (concat "{"
            (mapconcat
             (lambda (pair)
               (concat (nl-llm-jinja--repr (car pair)) ": "
                       (nl-llm-jinja--repr (cdr pair))))
             value ", ") "}"))
   ((nl-llm-jinja--tuple-p value)
    (let ((items (mapcar #'nl-llm-jinja--repr (nl-llm-jinja--array-values value))))
      (concat "(" (mapconcat #'identity items ", ")
              (if (= (length items) 1) ",)" ")"))))
   ((or (nl-llm-jinja--array-like-p value) (consp value))
    (concat "["
            (mapconcat #'nl-llm-jinja--repr
                       (if (nl-llm-jinja--array-like-p value)
                           (nl-llm-jinja--array-values value) value) ", ")
            "]"))
   (t (nl-llm-jinja--string value))))

(defun nl-llm-jinja--display (value)
  "Return the text parts b13726 gathers when displaying VALUE directly."
  (cond ((nl-llm-jinja--keyword-argument-p value) "")
        ((nl-llm-jinja--builtin-function-value-p value) "")
        ((nl-llm-jinja--array-like-p value)
         (mapconcat #'nl-llm-jinja--display (nl-llm-jinja--array-values value) ""))
        ((and (consp value) (not (consp (car value))))
         (mapconcat #'nl-llm-jinja--display value ""))
        ((or (hash-table-p value)
             (and (consp value) (consp (car value)))) "")
        (t (nl-llm-jinja--string value))))

(defun nl-llm-jinja--float-string (value)
  "Return VALUE using the b13726 shortest float representation."
  (let* ((printed (number-to-string value))
         (lower (downcase printed)))
    (cond
     ((string-match-p "nan" lower) "nan")
     ((string-match-p "inf" lower)
      (if (string-prefix-p "-" lower) "-inf" "inf"))
     (t
      (let* ((negative (or (< value 0) (string-prefix-p "-" printed)))
             (magnitude (abs value))
             (is-power-of-two (= (car (frexp magnitude)) 0.5))
             (precision (if (< magnitude 2.2250738585072014e-308) 0 14))
             digits exponent)
        (while (null digits)
          (let* ((scientific
                  (format (format "%%.%de" precision) magnitude))
                 (matched
                  (string-match
                   "\\`\\([0-9]+\\(?:\\.[0-9]+\\)?\\)[eE]\\([+-]?[0-9]+\\)\\'"
                   scientific))
                 (mantissa (if matched (match-string 1 scientific) "0"))
                 (candidate-digits
                  (replace-regexp-in-string "\\." "" mantissa))
                 (candidate-exponent
                  (if matched (string-to-number (match-string 2 scientific)) 0))
                 (candidate
                  (concat candidate-digits "e"
                          (number-to-string (- candidate-exponent precision)))))
            (cond
             ((or (= precision 16) (= (string-to-number candidate) magnitude))
              (setq digits candidate-digits exponent candidate-exponent))
             ((and is-power-of-two
                   (/= (aref candidate-digits
                             (1- (length candidate-digits))) ?9))
              (let* ((last (1- (length candidate-digits)))
                     (bumped (concat (substring candidate-digits 0 last)
                                     (char-to-string
                                      (1+ (aref candidate-digits last)))))
                     (bumped-value
                      (string-to-number
                       (concat bumped "e"
                               (number-to-string
                                (- candidate-exponent precision))))))
                (if (= bumped-value magnitude)
                    (setq digits bumped exponent candidate-exponent)
                  (setq precision (1+ precision)))))
             (t (setq precision (1+ precision))))))
        (while (and (> (length digits) 1) (eq (aref digits (1- (length digits))) ?0))
          (setq digits (substring digits 0 -1)))
        (let ((point (1+ exponent))
              (sign (if negative "-" "")))
          (if (and (> point -4) (<= point 16))
              (cond ((<= point 0)
                     (concat sign "0." (make-string (- point) ?0) digits))
                    ((>= point (length digits))
                     (concat sign digits
                             (make-string (- point (length digits)) ?0)
                             ".0"))
                    (t (concat sign (substring digits 0 point) "."
                               (substring digits point))))
            (concat sign (substring digits 0 1)
                    (if (> (length digits) 1)
                        (concat "." (substring digits 1)) "")
                    "e" (if (>= exponent 0) "+" "-")
                    (format "%02d" (abs exponent))))))))))

(defun nl-llm-jinja--float-json (value)
  "Return JSON's float spelling for VALUE as b13726 does."
  (let ((printed (nl-llm-jinja--float-string value)))
    (cond ((equal printed "nan") "NaN")
          ((equal printed "inf") "Infinity")
          ((equal printed "-inf") "-Infinity")
          (t printed))))

(defun nl-llm-jinja-render (compiled vars)
  "Render COMPILED with VARS and return the resulting string."
  (unless (and (vectorp compiled)
               (or (= (length compiled) 0)
                   (consp (aref compiled 0))))
    (error "Invalid compiled Jinja template"))
  (let ((context (make-hash-table :test 'equal))
        (nl-llm-jinja--tuple-identities (make-hash-table :test 'eq))
        (nl-llm-jinja--empty-array-identities (make-hash-table :test 'eq))
        (nl-llm-jinja--namespace-objects nil)
        (nl-llm-jinja--undefined-hint nil)
        (nl-llm-jinja--render-time (current-time)))
    (cond
     ((hash-table-p vars)
      (maphash (lambda (key value) (puthash key value context)) vars))
     ((and (listp vars) (keywordp (car-safe vars)))
      (while vars
        (let ((key (pop vars))
              (value (pop vars)))
          (puthash (if (keywordp key) (substring (symbol-name key) 1)
                     (if (symbolp key) (symbol-name key) key))
                   value context))))
     ((listp vars)
      (dolist (pair vars)
        (when (consp pair)
          (puthash (if (symbolp (car pair)) (symbol-name (car pair)) (car pair))
                   (cdr pair) context)))))
    (nl-llm-jinja--render-nodes compiled context)))

(provide 'nl-llm-jinja)

;;; nl-llm-jinja.el ends here

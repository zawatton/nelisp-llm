;;; nl-llm-grammar.el --- grammar constrained generation -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)

(cl-defstruct (nl-llm-grammar--parser
               (:constructor nl-llm-grammar--make-parser))
  source position depth)

(cl-defstruct (nl-llm-grammar--grammar
               (:constructor nl-llm-grammar--make-grammar))
  rules root token-rules stack-intern stack-ids next-stack-id)

(cl-defstruct (nl-llm-grammar--state
               (:constructor nl-llm-grammar--make-state))
  grammar stacks pending first-bytes)

(cl-defstruct (nl-llm-grammar--lazy-state
               (:constructor nl-llm-grammar--make-lazy-state))
  state words patterns tokens buffer buffered active)

(defun nl-llm-grammar--peek (parser &optional offset)
  "Return current character in PARSER, shifted by OFFSET."
  (let ((index (+ (nl-llm-grammar--parser-position parser) (or offset 0)))
        (source (nl-llm-grammar--parser-source parser)))
    (and (< index (length source)) (aref source index))))

(defun nl-llm-grammar--take (parser)
  "Consume and return current character in PARSER."
  (let ((char (nl-llm-grammar--peek parser)))
    (when char
      (setf (nl-llm-grammar--parser-position parser)
            (1+ (nl-llm-grammar--parser-position parser))))
    char))

(defun nl-llm-grammar--space (parser &optional newlines)
  "Skip spaces, comments, and optional NEWLINES in PARSER."
  (let ((again t))
    (while again
      (setq again nil)
      (while (memq (nl-llm-grammar--peek parser) '(32 9))
        (nl-llm-grammar--take parser))
      (when (= (or (nl-llm-grammar--peek parser) 0) ?#)
        (while (and (nl-llm-grammar--peek parser)
                    (not (memq (nl-llm-grammar--peek parser) '(10 13))))
          (nl-llm-grammar--take parser))
        (setq again t))
      (when newlines
        (while (memq (nl-llm-grammar--peek parser) '(10 13))
          (nl-llm-grammar--take parser)
          (setq again t))))))

(defun nl-llm-grammar--name-char-p (char)
  "Return non-nil if CHAR is part of a GBNF rule name."
  (and char (or (and (>= char ?a) (<= char ?z))
                (and (>= char ?A) (<= char ?Z))
                (and (>= char ?0) (<= char ?9))
                (= char ?-))))

(defun nl-llm-grammar--parse-name (parser)
  "Parse a GBNF rule name from PARSER."
  (let ((start (nl-llm-grammar--parser-position parser)))
    (while (nl-llm-grammar--name-char-p (nl-llm-grammar--peek parser))
      (nl-llm-grammar--take parser))
    (when (= start (nl-llm-grammar--parser-position parser))
      (error "Expected grammar rule name at character %d" start))
    (substring (nl-llm-grammar--parser-source parser) start
               (nl-llm-grammar--parser-position parser))))

(defun nl-llm-grammar--parse-char (parser)
  "Parse one grammar character from PARSER, including GBNF escapes."
  (let ((char (nl-llm-grammar--take parser)))
    (unless char (error "Unexpected end of grammar"))
    (if (/= char ?\\)
        char
      (let ((escape (nl-llm-grammar--take parser)))
        (unless escape (error "Incomplete grammar escape"))
        (cond
         ((= escape ?t) ?\t)
         ((= escape ?r) ?\r)
         ((= escape ?n) ?\n)
         ((memq escape '(?\\ ?\" ?\[ ?\] ?-)) escape)
         ((memq escape '(?x ?u ?U))
          (let* ((digits (cdr (assq escape '((?x . 2) (?u . 4) (?U . 8)))))
                 (value 0))
            (dotimes (_ digits)
              (let ((digit (nl-llm-grammar--take parser)))
                (unless (and digit (string-match-p
                                    "\\`[[:xdigit:]]\\'"
                                    (char-to-string digit)))
                  (error "Expected %d hexadecimal digits" digits))
                (setq value (+ (* value 16) (string-to-number
                                            (char-to-string digit) 16)))))
            (when (or (> value #x10ffff)
                      (and (>= value #xd800) (<= value #xdfff)))
              (error "Invalid Unicode scalar U+%X" value))
            value))
         (t (error "Unknown grammar escape: \\%c" escape)))))))

(defun nl-llm-grammar--parse-class (parser)
  "Parse a character class from PARSER."
  (nl-llm-grammar--take parser)
  (let ((negative (= (or (nl-llm-grammar--peek parser) 0) ?^)) ranges done)
    (when negative (nl-llm-grammar--take parser))
    (while (not done)
      (let ((char (nl-llm-grammar--peek parser)))
        (unless char (error "Unterminated character class"))
        (if (= char ?\])
            (progn (nl-llm-grammar--take parser) (setq done t))
          (let ((low (nl-llm-grammar--parse-char parser)))
            (if (and (= (or (nl-llm-grammar--peek parser) 0) ?-)
                     (nl-llm-grammar--peek parser 1)
                     (/= (nl-llm-grammar--peek parser 1) ?\]))
                (let ((high (progn (nl-llm-grammar--take parser)
                                   (nl-llm-grammar--parse-char parser))))
                  (push (cons low high) ranges))
              (push (cons low low) ranges))))))
    (when (null ranges) (error "Empty character class"))
    (list :class (nreverse ranges) negative)))

(defun nl-llm-grammar--parse-token (parser negative)
  "Parse numeric token set from PARSER, with NEGATIVE polarity."
  (unless (and (= (or (nl-llm-grammar--peek parser) 0) ?<)
               (= (or (nl-llm-grammar--peek parser 1) 0) ?\[))
    (error "Expected token set <[...]>"))
  (nl-llm-grammar--take parser)
  (nl-llm-grammar--take parser)
  (let ((ranges nil) (done nil))
    (while (not done)
      (let ((start (nl-llm-grammar--parser-position parser)) value)
        (while (and (nl-llm-grammar--peek parser)
                    (>= (nl-llm-grammar--peek parser) ?0)
                    (<= (nl-llm-grammar--peek parser) ?9))
          (nl-llm-grammar--take parser))
        (when (= start (nl-llm-grammar--parser-position parser))
          (error "Expected token ID"))
        (setq value (string-to-number
                     (substring (nl-llm-grammar--parser-source parser) start
                                (nl-llm-grammar--parser-position parser))))
        (when (> value #xffffffff) (error "Token ID is too large"))
        (if (= (or (nl-llm-grammar--peek parser) 0) ?-)
            (let (high)
              (nl-llm-grammar--take parser)
              (let ((high-start (nl-llm-grammar--parser-position parser)))
                (while (and (nl-llm-grammar--peek parser)
                            (>= (nl-llm-grammar--peek parser) ?0)
                            (<= (nl-llm-grammar--peek parser) ?9))
                  (nl-llm-grammar--take parser))
                (when (= high-start (nl-llm-grammar--parser-position parser))
                  (error "Expected upper token ID"))
                (setq high (string-to-number
                            (substring (nl-llm-grammar--parser-source parser)
                                       high-start
                                       (nl-llm-grammar--parser-position parser)))))
              (when (or (> high #xffffffff) (> value high))
                (error "Invalid token range"))
              (push (cons value high) ranges))
          (push (cons value value) ranges))
        (cond
         ((= (or (nl-llm-grammar--peek parser) 0) ?,)
          (nl-llm-grammar--take parser))
         ((and (= (or (nl-llm-grammar--peek parser) 0) ?\])
               (= (or (nl-llm-grammar--peek parser 1) 0) ?>))
          (nl-llm-grammar--take parser)
          (nl-llm-grammar--take parser)
          (setq done t))
         (t (error "Expected comma or token set close")))))
    (list :token (nreverse ranges) negative)))

(defun nl-llm-grammar--parse-atom (parser)
  "Parse one GBNF atom from PARSER."
  (let ((char (nl-llm-grammar--peek parser)) atom)
    (cond
     ((= (or char 0) ?\")
      (nl-llm-grammar--take parser)
      (let (chars done)
        (while (not done)
          (let ((next (nl-llm-grammar--peek parser)))
            (unless next (error "Unterminated grammar literal"))
            (if (= next ?\")
                (progn (nl-llm-grammar--take parser) (setq done t))
              (push (nl-llm-grammar--parse-char parser) chars))))
        (setq atom
              (list :sequence (mapcar (lambda (value) (list :char value))
                                      (nreverse chars))))))
     ((= (or char 0) ?\[)
      (setq atom (nl-llm-grammar--parse-class parser)))
     ((= (or char 0) ?.)
      (nl-llm-grammar--take parser)
      (setq atom '(:any)))
     ((= (or char 0) ?!)
      (nl-llm-grammar--take parser)
      (setq atom (nl-llm-grammar--parse-token parser t)))
     ((= (or char 0) ?<)
      (setq atom (nl-llm-grammar--parse-token parser nil)))
     ((= (or char 0) 40)
      (nl-llm-grammar--take parser)
      (setf (nl-llm-grammar--parser-depth parser)
            (1+ (nl-llm-grammar--parser-depth parser)))
      (when (> (nl-llm-grammar--parser-depth parser) 256)
        (error "Grammar nesting exceeds 256"))
      (nl-llm-grammar--space parser t)
      (let ((alternatives (nl-llm-grammar--parse-alternatives parser t)))
        (unless (= (or (nl-llm-grammar--peek parser) 0) 41)
          (error "Expected ')'"))
        (nl-llm-grammar--take parser)
        (setf (nl-llm-grammar--parser-depth parser)
              (1- (nl-llm-grammar--parser-depth parser)))
        (setq atom (list :alternatives alternatives))))
     ((nl-llm-grammar--name-char-p char)
      (setq atom (list :reference (nl-llm-grammar--parse-name parser))))
     (t (error "Expected grammar atom at character %d"
               (nl-llm-grammar--parser-position parser))))
    (nl-llm-grammar--space parser nil)
    (let ((op (nl-llm-grammar--peek parser)))
      (when (and (consp atom) (eq (car atom) :sequence)
                 (or (memq op '(?* ?+ ??)) (= (or op 0) ?{)))
        (when (null (cadr atom))
          (error "Cannot repeat an empty grammar literal"))
        (setq atom (list :alternatives (list (cadr atom)))))
      (while (or (memq op '(?* ?+ ??)) (= (or op 0) ?{))
        (setq atom (nl-llm-grammar--parse-repeat-suffix parser atom))
        (nl-llm-grammar--space parser nil)
        (setq op (nl-llm-grammar--peek parser)))
      atom)))

(defun nl-llm-grammar--parse-count (parser)
  "Parse a bounded decimal repetition count from PARSER."
  (let ((start (nl-llm-grammar--parser-position parser)))
    (while (and (nl-llm-grammar--peek parser)
                (>= (nl-llm-grammar--peek parser) ?0)
                (<= (nl-llm-grammar--peek parser) ?9))
      (nl-llm-grammar--take parser))
    (when (= start (nl-llm-grammar--parser-position parser))
      (error "Expected repetition integer"))
    (string-to-number
     (substring (nl-llm-grammar--parser-source parser) start
                (nl-llm-grammar--parser-position parser)))))

(defun nl-llm-grammar--parse-repeat-suffix (parser atom)
  "Parse one repetition suffix on ATOM from PARSER."
  (let ((op (nl-llm-grammar--peek parser)))
    (cond
     ((memq op '(?* ?+ ??))
      (nl-llm-grammar--take parser)
      (list :repeat atom (if (= op ?+) 1 0) (and (= op ??) 1)))
     ((= (or op 0) ?{)
      (nl-llm-grammar--take parser)
      (let ((minimum (nl-llm-grammar--parse-count parser)) maximum)
        (cond
         ((= (or (nl-llm-grammar--peek parser) 0) ?})
          (setq maximum minimum)
          (nl-llm-grammar--take parser))
         ((= (or (nl-llm-grammar--peek parser) 0) ?,)
          (nl-llm-grammar--take parser)
          (if (and (nl-llm-grammar--peek parser)
                   (>= (nl-llm-grammar--peek parser) ?0)
                   (<= (nl-llm-grammar--peek parser) ?9))
              (setq maximum (nl-llm-grammar--parse-count parser)))
          (unless (= (or (nl-llm-grammar--peek parser) 0) ?})
            (error "Expected '}' after repetition"))
          (nl-llm-grammar--take parser))
         (t (error "Expected ',' or '}' after repetition count")))
        (when (or (> minimum 2000) (and maximum (> maximum 2000)))
          (if (> minimum 2000)
              (error "Number of repetitions exceeds sane defaults")
            (setq maximum nil)))
        (when (and maximum (> minimum maximum))
          (error "Incorrect number of repetitions"))
        (list :repeat atom minimum maximum)))
     (t (error "Expected repetition suffix")))))

(defun nl-llm-grammar--parse-sequence (parser nested)
  "Parse one sequence from PARSER, respecting NESTED delimiters."
  (let (items done)
    (while (not done)
      (nl-llm-grammar--space parser nested)
      (let ((char (nl-llm-grammar--peek parser)))
        (cond
         ((or (null char) (= char ?|) (and nested (= char 41)))
          (setq done t))
         ((and (not nested) (memq char '(10 13)))
          (setq done t))
         (t
          (let ((atom (nl-llm-grammar--parse-atom parser)))
            (if (and (consp atom) (eq (car atom) :sequence))
                (setq items (nconc items (cadr atom)))
              (setq items (nconc items (list atom)))))))))
    items))

(defun nl-llm-grammar--parse-alternatives (parser nested)
  "Parse alternatives from PARSER."
  (let ((result (list (nl-llm-grammar--parse-sequence parser nested))))
    (while (= (or (nl-llm-grammar--peek parser) 0) ?|)
      (nl-llm-grammar--take parser)
      (nl-llm-grammar--space parser t)
      (setq result (nconc result
                          (list (nl-llm-grammar--parse-sequence parser nested)))))
    result))

(defun nl-llm-grammar--range-match-p (ranges char)
  "Return non-nil when CHAR is in RANGES."
  (let ((found nil))
    (while (and ranges (not found))
      (when (and (>= char (caar ranges)) (<= char (cdar ranges)))
        (setq found t))
      (setq ranges (cdr ranges)))
    found))

(defun nl-llm-grammar--rule-add (store next-id rule)
  "Store RULE at NEXT-ID in STORE and return the new next identifier."
  (puthash next-id rule store)
  (1+ next-id))

(defun nl-llm-grammar--compile-node (node store next-id names)
  "Compile NODE, storing helper rules in STORE; return (SYMBOL . NEXT-ID)."
  (pcase (car node)
    (:reference
     (let ((id (gethash (cadr node) names)))
       (unless id (error "Undefined grammar rule '%s'" (cadr node)))
       (cons (list :reference id) next-id)))
    ((or :char :class :any :token) (cons node next-id))
    (:alternatives
     (let ((id next-id) (following (1+ next-id)) alternatives)
       (dolist (sequence (cadr node))
         (let ((compiled (nl-llm-grammar--compile-sequence
                          sequence store following names)))
           (push (car compiled) alternatives)
           (setq following (cdr compiled))))
       (puthash id (vconcat (nreverse alternatives)) store)
       (cons (list :reference id) following)))
    (:repeat
     (let* ((compiled (nl-llm-grammar--compile-node
                       (cadr node) store next-id names))
            (child-result (car compiled))
            (child (if (and (consp child-result)
                            (eq (car child-result) :inline))
                       (cdr child-result)
                     (vector child-result)))
            (minimum (nth 2 node))
            (maximum (nth 3 node))
            (following (cdr compiled))
            (optional-count (if maximum (- maximum minimum) 1))
            (last-id nil))
       (dotimes (index optional-count)
         (let* ((id following)
                (tail (if (or (> index 0) (null maximum))
                          (vector (list :reference
                                        (if maximum (or last-id id) id)))
                        []))
                (production (vconcat child tail)))
           (puthash id (vector production []) store)
           (setq last-id id
                 following (1+ following))))
       (let ((prefix (apply #'vconcat
                            (make-list minimum child))))
         (cond
          ((> optional-count 0)
           (cons (cons :inline
                       (vconcat prefix (vector (list :reference last-id))))
                 following))
          (t (cons (cons :inline prefix) following))))))
    (_ (error "Unknown grammar node %S" node))))

(defun nl-llm-grammar--compile-sequence (sequence store next-id names)
  "Compile SEQUENCE and return (SYMBOLS . NEXT-ID)."
  (let ((symbols nil) (next next-id))
    (dolist (node sequence)
      (let ((compiled (nl-llm-grammar--compile-node node store next names)))
        (let ((value (car compiled)))
          (setq symbols
                (append symbols
                        (if (and (consp value) (eq (car value) :inline))
                            (append (cdr value) nil)
                          (list value))))
          (setq next (cdr compiled)))))
    (cons (vconcat symbols) next)))

(defun nl-llm-grammar--visit-left-recursion
    (rule-id rules nullable visiting visited depth)
  "Visit RULE-ID and signal when it participates in left recursion."
  (when (> depth 256) (error "Grammar rules exceed recursion limit"))
  (when (aref visiting rule-id) (error "Left recursion detected"))
  (aset visiting rule-id t)
  (let ((alternatives (append (aref rules rule-id) nil)))
    (when (cl-some (lambda (alternative) (= (length alternative) 0))
                   alternatives)
      (aset nullable rule-id t))
    (dolist (alternative alternatives)
      (let ((symbols (append alternative nil)) (leading t))
        (while (and symbols leading)
          (let ((symbol (car symbols)))
            (if (eq (car-safe symbol) :reference)
                (progn
                  (nl-llm-grammar--visit-left-recursion
                   (cadr symbol) rules nullable visiting visited (1+ depth))
                  (unless (aref nullable (cadr symbol))
                    (setq leading nil)))
              (setq leading nil)))
          (setq symbols (cdr symbols))))))
  (aset visiting rule-id nil)
  (aset visited rule-id t))

(defun nl-llm-grammar--check-left-recursion (rules)
  "Reject left-recursive rules in RULES."
  (let* ((count (length rules))
         (nullable (make-vector count nil))
         (visiting (make-vector count nil))
         (visited (make-vector count nil)))
    (dotimes (rule-id count)
      (nl-llm-grammar--visit-left-recursion
       rule-id rules nullable visiting visited 0))))

(defun nl-llm-grammar-parse (string &optional root)
  "Parse GBNF STRING and return a grammar object.
ROOT selects the start rule and defaults to `root'."
  (unless (stringp string) (error "Grammar must be a string"))
  (let ((parser (nl-llm-grammar--make-parser :source string :position 0 :depth 0))
        (definitions nil) (names (make-hash-table :test 'equal)) (index 0))
    (nl-llm-grammar--space parser t)
    (while (nl-llm-grammar--peek parser)
      (let ((name (nl-llm-grammar--parse-name parser)))
        (when (gethash name names) (error "Duplicate grammar rule '%s'" name))
        (nl-llm-grammar--space parser nil)
        (unless (and (= (or (nl-llm-grammar--peek parser) 0) ?:)
                     (= (or (nl-llm-grammar--peek parser 1) 0) ?:)
                     (= (or (nl-llm-grammar--peek parser 2) 0) ?=))
          (error "Expected ::= after grammar rule '%s'" name))
        (dotimes (_ 3) (nl-llm-grammar--take parser))
        (nl-llm-grammar--space parser t)
        (puthash name index names)
        (push (cons name (nl-llm-grammar--parse-alternatives parser nil))
              definitions)
        (setq index (1+ index))
        (when (and (nl-llm-grammar--peek parser)
                   (not (memq (nl-llm-grammar--peek parser) '(10 13))))
          (error "Expected newline or end after grammar rule '%s'" name))
        (nl-llm-grammar--space parser t)))
    (setq definitions (nreverse definitions))
    (unless definitions (error "Grammar has no rules"))
    (let* ((root-name (or root "root"))
           (root-id (gethash root-name names))
           (store (make-hash-table :test 'eql))
           (next-id (length definitions))
           (rules nil))
      (unless root-id (error "Undefined grammar root '%s'" root-name))
      (dolist (definition definitions)
        (let ((alternatives nil))
          (dolist (sequence (cdr definition))
            (let ((compiled (nl-llm-grammar--compile-sequence
                             sequence store next-id names)))
              (push (car compiled) alternatives)
              (setq next-id (cdr compiled))))
          (puthash (gethash (car definition) names)
                   (vconcat (nreverse alternatives)) store)))
      (setq rules (make-vector next-id nil))
      (maphash (lambda (id rule) (aset rules id rule)) store)
      (dotimes (rule-id (length rules))
        (unless (aref rules rule-id)
          (error "Undefined grammar rule identifier %d" rule-id)))
      (nl-llm-grammar--check-left-recursion rules)
      (nl-llm-grammar--make-grammar
       :rules rules :root root-id
       :token-rules (nl-llm-grammar--collect-token-ranges rules)
       :stack-intern (make-hash-table :test 'equal)
       :stack-ids (make-hash-table :test 'eq)
       :next-stack-id 1))))

(defun nl-llm-grammar--collect-token-ranges (rules)
  "Return merged opaque token ranges found in compiled RULES."
  (let (ranges)
    (dotimes (rule-id (length rules))
      (let ((alternatives (aref rules rule-id)))
        (dotimes (alternative-id (length alternatives))
          (dolist (symbol (append (aref alternatives alternative-id) nil))
            (when (eq (car-safe symbol) :token)
              (dolist (range (cadr symbol))
                (push (cons (car range) (cdr range)) ranges)))))))
    (let ((sorted (sort ranges (lambda (left right) (< (car left) (car right)))))
          merged)
      (dolist (range sorted)
        (if (and merged (<= (car range) (1+ (cdar merged))))
            (setcdr (car merged) (max (cdar merged) (cdr range)))
          (push (cons (car range) (cdr range)) merged)))
      (nreverse merged))))

(defun nl-llm-grammar--position (rule alt index)
  "Create an immutable grammar position."
  (vector rule alt index))

(defun nl-llm-grammar--stack-push (grammar rule alt index tail)
  "Return an interned GRAMMAR stack node for position and TAIL."
  (let* ((tail-id (if tail
                      (gethash tail (nl-llm-grammar--grammar-stack-ids grammar))
                    0))
         (key (vector rule alt index tail-id))
         (table (nl-llm-grammar--grammar-stack-intern grammar))
         (node (gethash key table)))
    (or node
        (let ((node (cons (nl-llm-grammar--position rule alt index) tail))
              (next-id (nl-llm-grammar--grammar-next-stack-id grammar)))
          (puthash key node table)
          (puthash node next-id (nl-llm-grammar--grammar-stack-ids grammar))
          (setf (nl-llm-grammar--grammar-next-stack-id grammar) (1+ next-id))
          node))))

(defun nl-llm-grammar--advance (grammar stack &optional next-char)
  "Expand STACK to terminal stacks, optionally retaining NEXT-CHAR matches."
  (let ((todo (list (cons stack nil)))
        (seen (make-hash-table :test 'equal)) result
        (stack-ids (nl-llm-grammar--grammar-stack-ids grammar)))
    (while todo
      (let* ((entry (pop todo))
             (candidate (car entry))
             (path (cl-remove-if (lambda (call) (eq candidate (aref call 1)))
                                 (cdr entry)))
             (key (cons (if candidate (gethash candidate stack-ids) 0)
                        (mapcar (lambda (call)
                                  (list (aref call 0)
                                        (if (aref call 1)
                                            (gethash (aref call 1) stack-ids)
                                          0)
                                        (aref call 2)))
                                path))))
        (unless (gethash key seen)
          (puthash key t seen)
          (if (null candidate)
              (unless next-char (push nil result))
            (let* ((position (car candidate))
                   (rule (aref (nl-llm-grammar--grammar-rules grammar)
                               (aref position 0)))
                   (alternative (aref rule (aref position 1)))
                   (symbol (aref alternative (aref position 2))))
              (if (eq (car-safe symbol) :reference)
                  (let* ((rule-id (cadr symbol))
                         (base (cdr candidate))
                         (suffix-index (1+ (aref position 2)))
                         (suffix (if (< suffix-index (length alternative))
                                     (nl-llm-grammar--stack-push
                                      grammar (aref position 0)
                                      (aref position 1) suffix-index base)
                                   base))
                         (target (aref (nl-llm-grammar--grammar-rules grammar)
                                       rule-id)))
                    (let* ((active (cl-find-if
                                    (lambda (call) (= rule-id (aref call 0)))
                                    path))
                           (next-path
                            (if active
                                (progn
                                  (when (> (length candidate) (aref active 2))
                                    (error "Stack-growing nullable recursion"))
                                  path)
                              (cons (vector rule-id suffix
                                            (1+ (length suffix)))
                                    path))))
                      (dotimes (alt-index (length target))
                        (let ((next-stack
                               (if (> (length (aref target alt-index)) 0)
                                   (nl-llm-grammar--stack-push
                                    grammar rule-id alt-index 0 suffix)
                                 suffix)))
                          (push (cons next-stack next-path) todo)))))
                (when (or (null next-char)
                          (nl-llm-grammar--matches-char-p symbol next-char))
                  (push candidate result))))))))
    (nreverse result)))

(defun nl-llm-grammar--matches-char-p (symbol char)
  "Return non-nil when terminal SYMBOL accepts CHAR."
  (pcase (car symbol)
    (:char (= (cadr symbol) char))
    (:any (and (<= 0 char) (<= char #x10ffff)
               (not (and (>= char #xd800) (<= char #xdfff)))))
    (:class
     (let ((match (nl-llm-grammar--range-match-p (cadr symbol) char)))
       (if (nth 2 symbol) (not match) match)))
    (_ nil)))

(defun nl-llm-grammar--partial-matches-p (symbol pending)
  "Return non-nil if PENDING can complete to a character matched by SYMBOL."
  (let* ((length (length pending))
         (first (aref pending 0))
         (need (cond ((<= #xc2 first #xdf) 1)
                     ((<= #xe0 first #xef) 2)
                     ((<= #xf0 first #xf4) 3)
                     (t -1)))
         (value (logand first (cond ((= need 1) #x1f)
                                    ((= need 2) #x0f)
                                    ((= need 3) #x07)
                                    (t 0))))
         (offset 1)
         (valid-prefix
          (or (= length 1)
              (let ((second (aref pending 1)))
                (and (or (/= first #xe0) (>= second #xa0))
                     (or (/= first #xed) (<= second #x9f))
                     (or (/= first #xf0) (>= second #x90))
                     (or (/= first #xf4) (<= second #x8f)))))))
    (while (< offset length)
      (setq value (+ (ash value 6) (logand (aref pending offset) #x3f))
            offset (1+ offset)))
    (let* ((remaining (- need (1- length)))
           (low (ash value (* remaining 6)))
           (high (min #x10ffff (+ low (1- (ash 1 (* remaining 6)))))))
      (when (and (= low 0) (= remaining 2)) (setq low #x800))
      (when (and (= low 0) (= remaining 3)) (setq low #x10000))
      (when (and valid-prefix (<= low high))
        (let ((segments (delq nil
                              (list (and (< low #xd800)
                                         (cons low (min high #xd7ff)))
                                    (and (> high #xdfff)
                                         (cons (max low #xe000) high)))))
              (ranges (and (eq (car symbol) :class) (cadr symbol))))
          (pcase (car symbol)
            (:any t)
            (:char (cl-some (lambda (segment)
                              (and (<= (car segment) (cadr symbol))
                                   (<= (cadr symbol) (cdr segment))))
                            segments))
            (:class
             (if (not (nth 2 symbol))
                 (cl-some (lambda (range)
                            (cl-some (lambda (segment)
                                       (and (<= (car range) (cdr segment))
                                            (<= (car segment) (cdr range))))
                                     segments))
                          ranges)
               (not
                (cl-some
                 (lambda (range)
                   (cl-some (lambda (segment)
                              (and (<= (car range) (cdr segment))
                                   (<= (car segment) (cdr range))))
                            segments))
                 ranges))))
            (_ nil)))))))

(defun nl-llm-grammar--stack-accepts-char (grammar stack char &optional next-char)
  "Advance GRAMMAR STACK after consuming CHAR, or return nil."
  (if (null stack)
      nil
    (let* ((position (car stack))
           (rule (aref (nl-llm-grammar--grammar-rules grammar)
                       (aref position 0)))
           (alternative (aref rule (aref position 1)))
           (symbol (aref alternative (aref position 2))))
      (when (nl-llm-grammar--matches-char-p symbol char)
        (let* ((base (cdr stack))
               (next-index (1+ (aref position 2)))
               (next-stack (if (< next-index (length alternative))
                               (nl-llm-grammar--stack-push
                                grammar (aref position 0) (aref position 1)
                                next-index base)
                             base)))
          (nl-llm-grammar--advance grammar next-stack next-char))))))

(defun nl-llm-grammar--matches-token-p (symbol token)
  "Return non-nil when token terminal SYMBOL accepts TOKEN."
  (and (eq (car-safe symbol) :token)
       (let ((match (nl-llm-grammar--range-match-p (cadr symbol) token)))
         (if (nth 2 symbol) (not match) match))))

(defun nl-llm-grammar--stack-accepts-token (grammar stack token)
  "Advance GRAMMAR STACK after consuming TOKEN, or return nil."
  (when stack
    (let* ((position (car stack))
           (rule (aref (nl-llm-grammar--grammar-rules grammar)
                       (aref position 0)))
           (alternative (aref rule (aref position 1)))
           (symbol (aref alternative (aref position 2))))
      (when (nl-llm-grammar--matches-token-p symbol token)
        (let* ((base (cdr stack))
               (next-index (1+ (aref position 2)))
               (next-stack (if (< next-index (length alternative))
                               (nl-llm-grammar--stack-push
                                grammar (aref position 0) (aref position 1)
                                next-index base)
                             base)))
          (nl-llm-grammar--advance grammar next-stack))))))

(defun nl-llm-grammar-accept-token (state token piece)
  "Return STATE after accepting TOKEN with unibyte UTF-8 PIECE.
TOKEN is an integer ID.  Token terminals consume IDs; other terminals
consume the token's PIECE using `nl-llm-grammar-accept'."
  (unless (and (integerp token) (<= 0 token) (<= token #xffffffff))
    (error "Invalid grammar token ID"))
  (unless (nl-llm-grammar--state-p state) (error "Not a grammar state"))
  (if (> (length (nl-llm-grammar--state-pending state)) 0)
      (nl-llm-grammar-accept state piece)
    (let* ((grammar (nl-llm-grammar--state-grammar state))
           (stacks (nl-llm-grammar--state-stacks state))
           next)
      (dolist (stack stacks)
        (setq next (nconc next
                          (nl-llm-grammar--stack-accepts-token
                           grammar stack token))))
      (if next
          (nl-llm-grammar--make-state
           :grammar grammar :stacks (delete-dups next) :pending ""
           :first-bytes (nl-llm-grammar--first-byte-map grammar next))
        (if (nl-llm-grammar--range-match-p
             (nl-llm-grammar--grammar-token-rules grammar) token)
            (error "Opaque token ID is not accepted by grammar")
          (nl-llm-grammar-accept state piece))))))

(defun nl-llm-grammar-allowed-tokens (state tokens)
  "Return a bool-vector for candidate TOKENS in STATE.
Each candidate is a cons of integer token ID and unibyte UTF-8 piece."
  (unless (and (vectorp tokens) (not (stringp tokens)))
    (error "TOKENS must be a vector"))
  (let ((allowed (make-bool-vector (length tokens) nil)) (index 0))
    (while (< index (length tokens))
      (let ((candidate (aref tokens index)))
        (when (and (consp candidate) (integerp (car candidate))
                   (stringp (cdr candidate)))
          (condition-case nil
              (progn (nl-llm-grammar-accept-token state (car candidate)
                                                  (cdr candidate))
                     (aset allowed index t))
            (error nil))))
      (setq index (1+ index)))
    allowed))

(defun nl-llm-grammar--utf8-bytes (string)
  "Return STRING as unibyte UTF-8 for reference-compatible byte offsets."
  (if (multibyte-string-p string)
      (encode-coding-string string 'utf-8 t)
    string))

(defun nl-llm-grammar-lazy-start (grammar &optional trigger-words
                                          trigger-patterns trigger-tokens)
  "Create a lazy matcher for GRAMMAR.
TRIGGER-WORDS are literal strings, TRIGGER-PATTERNS are Emacs regexps,
and TRIGGER-TOKENS are integer token IDs.  Trigger-token pieces are
included in the constrained grammar, as in llama.cpp b13726."
  (unless (nl-llm-grammar--grammar-p grammar)
    (error "Not a grammar"))
  (dolist (value (append trigger-words trigger-patterns))
    (unless (stringp value) (error "Grammar triggers must be strings")))
  (dolist (token trigger-tokens)
    (unless (and (integerp token) (<= 0 token) (<= token #xffffffff))
      (error "Invalid grammar trigger token ID")))
  (nl-llm-grammar--make-lazy-state
   :state (nl-llm-grammar-start grammar)
   :words (mapcar #'nl-llm-grammar--utf8-bytes trigger-words)
   :patterns (copy-sequence trigger-patterns)
   :tokens (copy-sequence trigger-tokens)
   :buffer "" :buffered nil :active nil))

(defun nl-llm-grammar-lazy-active-p (state)
  "Return non-nil when lazy grammar STATE has triggered."
  (and (nl-llm-grammar--lazy-state-p state)
       (nl-llm-grammar--lazy-state-active state)))

(defun nl-llm-grammar-lazy-allowed (state tokens)
  "Return candidate mask for lazy STATE and (TOKEN-ID . PIECE) TOKENS.
All candidates remain allowed while STATE awaits a trigger."
  (unless (nl-llm-grammar--lazy-state-p state)
    (error "Not a lazy grammar state"))
  (if (nl-llm-grammar-lazy-active-p state)
      (nl-llm-grammar-allowed-tokens
       (nl-llm-grammar--lazy-state-state state) tokens)
    (make-bool-vector (length tokens) t)))

(defun nl-llm-grammar--lazy-trigger-start (state)
  "Return byte position of the earliest trigger in lazy STATE, or nil."
  (let ((buffer (nl-llm-grammar--lazy-state-buffer state)) best)
    (dolist (word (nl-llm-grammar--lazy-state-words state))
      (when (> (length word) 0)
        (let ((position (string-match (regexp-quote word) buffer)))
          (when (and position (or (null best) (< position best)))
            (setq best position)))))
    (dolist (pattern (nl-llm-grammar--lazy-state-patterns state))
      (when (string-match
             (nl-llm-grammar--utf8-bytes
              (nl-llm-grammar--ecmascript-regexp pattern)) buffer)
        (let* ((anchored (and (> (length pattern) 1)
                              (= (aref pattern 0) ?^)
                              (= (aref pattern (1- (length pattern))) ?$)))
               (complete (or (not anchored)
                             (and (= (match-beginning 0) 0)
                                  (= (match-end 0) (length buffer)))))
               (position (match-beginning 0)) (group 1))
          (while (and (< group (/ (length (match-data)) 2))
                      (or (null (match-beginning group))
                          (= (match-beginning group)
                             (match-end group))))
            (setq group (1+ group)))
          (when (< group (/ (length (match-data)) 2))
            (setq position (match-beginning group)))
          (when (and complete position (or (null best) (< position best)))
            (setq best position)))))
    best))

(defun nl-llm-grammar--ecmascript-regexp (pattern)
  "Translate common ECMAScript grouping in PATTERN to Emacs regexp syntax."
  (let ((pattern (if (multibyte-string-p pattern) pattern
                   (decode-coding-string pattern 'utf-8 t)))
        (index 0) (in-class nil) (escaped nil) (result ""))
    (while (< index (length pattern))
      (let ((char (aref pattern index)))
        (cond
         (escaped
          (setq result (concat result (string char)) escaped nil))
         ((= char ?\\)
          (setq result (concat result (string char)) escaped t))
         ((= char ?\[)
          (setq in-class t result (concat result (string char))))
         ((= char ?\])
          (setq in-class nil result (concat result (string char))))
         ((and (not in-class) (memq char '(?\( ?\))))
          (setq result (concat result (string ?\\ char))))
         ((and (not in-class) (= char ?|))
          (setq result (concat result "\\|")))
         (t (setq result (concat result (string char))))))
      (setq index (1+ index)))
    result))

(defun nl-llm-grammar-lazy-accept (state token piece)
  "Return a new lazy STATE after accepting token ID TOKEN with PIECE.
PIECE must be unibyte UTF-8.  Trigger matches replay only bytes from
the first trigger match onward through the underlying grammar."
  (unless (and (nl-llm-grammar--lazy-state-p state)
               (integerp token) (<= 0 token) (<= token #xffffffff)
               (stringp piece) (not (multibyte-string-p piece)))
    (error "Invalid lazy grammar token"))
  (if (nl-llm-grammar-lazy-active-p state)
      (nl-llm-grammar--make-lazy-state
       :state (nl-llm-grammar-accept-token
               (nl-llm-grammar--lazy-state-state state) token piece)
       :words (nl-llm-grammar--lazy-state-words state)
       :patterns (nl-llm-grammar--lazy-state-patterns state)
       :tokens (nl-llm-grammar--lazy-state-tokens state)
       :buffer "" :buffered nil :active t)
    (if (memq token (nl-llm-grammar--lazy-state-tokens state))
        (nl-llm-grammar--make-lazy-state
         :state (nl-llm-grammar-accept-token
                 (nl-llm-grammar--lazy-state-state state) token piece)
         :words (nl-llm-grammar--lazy-state-words state)
         :patterns (nl-llm-grammar--lazy-state-patterns state)
         :tokens (nl-llm-grammar--lazy-state-tokens state)
         :buffer "" :buffered nil :active t)
      (let* ((buffer (concat (nl-llm-grammar--lazy-state-buffer state) piece))
             (item (vector token piece
                           (length (nl-llm-grammar--lazy-state-buffer state))
                           (length buffer)))
             (buffered (append (nl-llm-grammar--lazy-state-buffered state)
                               (list item)))
             (next (nl-llm-grammar--make-lazy-state
                    :state (nl-llm-grammar--lazy-state-state state)
                    :words (nl-llm-grammar--lazy-state-words state)
                    :patterns (nl-llm-grammar--lazy-state-patterns state)
                    :tokens (nl-llm-grammar--lazy-state-tokens state)
                    :buffer buffer :buffered buffered :active nil))
             (start (nl-llm-grammar--lazy-trigger-start next)))
        (if (null start)
            next
          (let ((grammar-state (nl-llm-grammar--lazy-state-state next)))
            (dolist (entry buffered)
              (let* ((begin (aref entry 2)) (end (aref entry 3)))
                (when (> end start)
                  (let* ((offset (max 0 (- start begin)))
                         (suffix (substring (aref entry 1) offset)))
                    (setq grammar-state
                          (nl-llm-grammar-accept-token
                           grammar-state (aref entry 0) suffix))))))
            (nl-llm-grammar--make-lazy-state
             :state grammar-state
             :words (nl-llm-grammar--lazy-state-words next)
             :patterns (nl-llm-grammar--lazy-state-patterns next)
             :tokens (nl-llm-grammar--lazy-state-tokens next)
             :buffer "" :buffered nil :active t)))))))


(defun nl-llm-grammar--class-lead-p (ranges byte)
  "Return non-nil when a positive class RANGES can start with BYTE."
  (let (low high)
    (cond
     ((< byte #x80) (setq low byte high byte))
     ((and (>= byte #xc2) (<= byte #xdf))
      (setq low (ash (logand byte #x1f) 6)
            high (+ low #x3f)))
     ((and (>= byte #xe0) (<= byte #xef))
      (setq low (ash (logand byte #x0f) 12)
            high (+ low #xfff))
      (when (= byte #xe0) (setq low #x800))
      (when (= byte #xed) (setq high #xd7ff)))
     ((and (>= byte #xf0) (<= byte #xf4))
      (setq low (ash (logand byte #x07) 18)
            high (+ low #x3ffff))
      (when (= byte #xf0) (setq low #x10000))
      (when (= byte #xf4) (setq high #x10ffff))))
    (and low
         (let ((found nil))
           (while (and ranges (not found))
             (when (and (<= (caar ranges) high) (<= low (cdar ranges)))
               (setq found t))
             (setq ranges (cdr ranges)))
           found))))

(defun nl-llm-grammar--first-byte-map (grammar stacks)
  "Return byte bitmap for terminals at the heads of STACKS."
  (let ((map (make-bool-vector 256 nil)))
    (dolist (stack stacks)
      (when stack
        (let* ((position (car stack))
               (symbol (aref
                        (aref (aref (nl-llm-grammar--grammar-rules grammar)
                                    (aref position 0))
                              (aref position 1))
                        (aref position 2))))
          (pcase (car symbol)
            (:char
             (let ((encoded (encode-coding-string
                             (char-to-string (cadr symbol)) 'utf-8 t)))
               (when (> (length encoded) 0) (aset map (aref encoded 0) t))))
            (:any
             (dotimes (byte 128) (aset map byte t))
             (let ((byte #xc2))
               (while (<= byte #xf4)
                 (when (or (<= byte #xdf) (>= byte #xe0))
                   (aset map byte t))
                 (setq byte (1+ byte)))))
            (:class
             (let ((negative (nth 2 symbol)) (byte 0))
               (while (<= byte #xf4)
                 (when (and (or (< byte #x80)
                                (and (>= byte #xc2) (<= byte #xdf))
                                (and (>= byte #xe0) (<= byte #xef))
                                (and (>= byte #xf0) (<= byte #xf4)))
                            (or negative
                                (nl-llm-grammar--class-lead-p
                                 (cadr symbol) byte)))
                   (aset map byte t))
                 (setq byte (1+ byte)))))))))
    map))

(defun nl-llm-grammar-start (grammar)
  "Create an initial matching state for GRAMMAR."
  (unless (nl-llm-grammar--grammar-p grammar) (error "Not a parsed grammar"))
  (let ((root (nl-llm-grammar--grammar-root grammar)) stacks)
    (dotimes (alt-index
              (length (aref (nl-llm-grammar--grammar-rules grammar) root)))
      (let* ((alternative
              (aref (aref (nl-llm-grammar--grammar-rules grammar) root) alt-index))
             (stack (if (> (length alternative) 0)
                        (nl-llm-grammar--stack-push grammar root alt-index 0 nil) nil)))
        (setq stacks (append stacks (nl-llm-grammar--advance grammar stack)))))
    (nl-llm-grammar--make-state
     :grammar grammar :stacks stacks :pending ""
     :first-bytes (nl-llm-grammar--first-byte-map grammar stacks))))

(defun nl-llm-grammar--utf8-decode (bytes)
  "Return (CHARS . PENDING) for unibyte UTF-8 BYTES.
Signal an error for malformed UTF-8."
  (unless (and (stringp bytes) (not (multibyte-string-p bytes)))
    (error "Grammar pieces must be unibyte UTF-8 strings"))
  (let ((index 0) (length (length bytes)) chars pending)
    (while (and (< index length) (not pending))
      (let* ((first (aref bytes index))
             (need (cond ((< first #x80) 0)
                         ((and (>= first #xc2) (<= first #xdf)) 1)
                         ((and (>= first #xe0) (<= first #xef)) 2)
                         ((and (>= first #xf0) (<= first #xf4)) 3)
                         (t (error "Malformed UTF-8 lead byte")))))
        (if (> (+ index need) (1- length))
            (let ((present (- length index 1)) (offset 1))
              (while (<= offset present)
                (let ((byte (aref bytes (+ index offset))))
                  (unless (and (>= byte #x80) (<= byte #xbf))
                    (error "Malformed UTF-8 continuation byte"))
                  (when (and (= offset 1)
                             (or (and (= first #xe0) (< byte #xa0))
                                 (and (= first #xed) (> byte #x9f))
                                 (and (= first #xf0) (< byte #x90))
                                 (and (= first #xf4) (> byte #x8f))))
                    (error "Invalid UTF-8 prefix")))
                (setq offset (1+ offset)))
              (setq pending (substring bytes index)))
          (let ((value (logand first (cond ((= need 0) #x7f)
                                           ((= need 1) #x1f)
                                           ((= need 2) #x0f)
                                           (t #x07)))))
            (dotimes (offset need)
              (let ((byte (aref bytes (+ index offset 1))))
                (unless (and (>= byte #x80) (<= byte #xbf))
                  (error "Malformed UTF-8 continuation byte"))
                (setq value (+ (ash value 6) (logand byte #x3f)))))
            (when (or (and (= need 2) (< value #x800))
                      (and (= need 3) (< value #x10000))
                      (> value #x10ffff)
                      (and (>= value #xd800) (<= value #xdfff)))
              (error "Invalid UTF-8 scalar"))
            (push value chars)
            (setq index (+ index need 1))))))
    (cons (nreverse chars) pending)))

(defun nl-llm-grammar-accept (state piece)
  "Return a new state after accepting unibyte UTF-8 PIECE in STATE."
  (unless (nl-llm-grammar--state-p state) (error "Not a grammar state"))
  (unless (and (stringp piece) (not (multibyte-string-p piece)))
    (error "Grammar pieces must be unibyte UTF-8 strings"))
  (let* ((decoded (nl-llm-grammar--utf8-decode
                   (concat (nl-llm-grammar--state-pending state) piece)))
         (chars (car decoded))
         (pending (or (cdr decoded) ""))
         (grammar (nl-llm-grammar--state-grammar state))
         (stacks (nl-llm-grammar--state-stacks state)))
    (let ((remaining chars))
      (while remaining
       (let ((char (pop remaining)) (next-char (car remaining))
             (next nil) (seen (make-hash-table :test 'eq)))
        (dolist (stack stacks)
          (dolist (candidate
                   (nl-llm-grammar--stack-accepts-char
                    grammar stack char next-char))
            (unless (gethash candidate seen)
              (puthash candidate t seen)
              (push candidate next))))
        (unless next (error "Piece is not accepted by grammar"))
        (setq stacks (nreverse next)))))
    (nl-llm-grammar--make-state
     :grammar grammar :stacks stacks :pending pending
     :first-bytes (nl-llm-grammar--first-byte-map grammar stacks))))

(defun nl-llm-grammar--partial-state-valid-p (state)
  "Return non-nil if STATE's partial UTF-8 can match its next terminal."
  (let ((pending (nl-llm-grammar--state-pending state)))
    (or (equal pending "")
        (cl-some
         (lambda (stack)
           (and stack
                (let* ((position (car stack))
                       (symbol (aref
                                (aref
                                 (aref
                                  (nl-llm-grammar--grammar-rules
                                   (nl-llm-grammar--state-grammar state))
                                  (aref position 0))
                                 (aref position 1))
                                (aref position 2))))
                  (nl-llm-grammar--partial-matches-p symbol pending))))
         (nl-llm-grammar--state-stacks state)))))

(defun nl-llm-grammar-allowed (state pieces)
  "Return a bool-vector showing which PIECES can follow STATE."
  (unless (and (vectorp pieces) (not (stringp pieces)))
    (error "PIECES must be a vector"))
  (let ((allowed (make-bool-vector (length pieces) nil)) (index 0))
    (while (< index (length pieces))
      (let ((piece (aref pieces index)))
        (when (or (> (length (nl-llm-grammar--state-pending state)) 0)
                  (= (length piece) 0)
                  (aref (nl-llm-grammar--state-first-bytes state)
                        (aref piece 0)))
          (condition-case nil
              (let ((next (nl-llm-grammar-accept state piece)))
                (when (nl-llm-grammar--partial-state-valid-p next)
                  (aset allowed index t)))
            (error nil))))
      (setq index (1+ index)))
    allowed))

(defun nl-llm-grammar-done-p (state)
  "Return non-nil when STATE has accepted the complete grammar."
  (and (nl-llm-grammar--state-p state)
       (equal (nl-llm-grammar--state-pending state) "")
       (memq nil (nl-llm-grammar--state-stacks state))))

(provide 'nl-llm-grammar)
;;; nl-llm-grammar.el ends here

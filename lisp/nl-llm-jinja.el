;;; nl-llm-jinja.el --- Jinja templates for NeLisp LLM -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Commentary:

;; A compact Jinja compiler and renderer used by the chat layer.

;;; Code:

(require 'cl-lib)

(defconst nl-llm-jinja--missing (make-symbol "nl-llm-jinja-missing"))

(defun nl-llm-jinja--find-operator (expression operators)
  "Find the rightmost top-level operator in EXPRESSION from OPERATORS."
  (let ((position 0) (length (length expression)) (quote-char nil)
        (depth 0) (found nil))
    (while (< position length)
      (let ((character (aref expression position)))
        (cond
         (quote-char
          (cond ((eq character ?\\) (setq position (1+ position)))
                ((eq character quote-char) (setq quote-char nil))))
         ((memq character '(39 34)) (setq quote-char character))
         ((memq character '(?\( ?\[)) (setq depth (1+ depth)))
         ((memq character '(?\) ?\])) (setq depth (1- depth)))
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
                     (unary-minus (and (equal operator "-")
                                       (or (string-empty-p left)
                                           (memq (aref left (1- (length left)))
                                                 '(43 45 42 47 37 126)))))
                     (slash-part (and (equal operator "/")
                                      (or (and (> position 0)
                                               (= (aref expression (1- position)) 47))
                                          (and (< end length)
                                               (= (aref expression end) 47)))))
                     (better (or (null found) (> position (cdr found))
                                 (and (= position (cdr found))
                                      (> op-length (length (car found)))))))
                (when (and better (not unary-minus) (not slash-part)
                           (<= end length)
                           before-ok after-ok
                           (equal (substring expression position end) operator))
                  (setq found (cons operator position)))))))
         (t nil)))
      (setq position (1+ position)))
    found))

(defun nl-llm-jinja--parse-expression (expression)
  "Compile one Jinja EXPRESSION into a small expression tree."
  (let ((expression (string-trim expression))
        (groups '(("or") ("and") ("==" "!=" ">=" "<=" ">" "<"
                   " not in " " in ")
                  ("~") ("+" "-") ("*" "//" "/" "%")))
        (match nil))
    (when (and (> (length expression) 1)
               (= (aref expression 0) ?\()
               (= (aref expression (1- (length expression))) ?\)))
      (let ((inside (substring expression 1 -1)))
        (unless (> (length (nl-llm-jinja--split-arguments inside)) 1)
          (setq expression inside))))
    (when (string-match " not in " expression)
      (setq match (cons "not in" (1+ (match-beginning 0)))))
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
            (list 'binary (string-trim operator)
                  (nl-llm-jinja--parse-expression left)
                  (nl-llm-jinja--parse-expression right)))
        (if (string-match
             "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+\\(divisibleby\\|equalto\\|sameas\\)(\\(.+\\))\\'"
             expression)
            (list 'test (match-string 2 expression)
                  (nl-llm-jinja--parse-expression (match-string 1 expression))
                  (nl-llm-jinja--parse-expression (match-string 3 expression)))
          (if (string-match
             "\\`\\(.+?\\)[[:space:]]+is[[:space:]]+\\(defined\\|undefined\\|none\\|number\\|integer\\|float\\|string\\|mapping\\|sequence\\|iterable\\|true\\|false\\|odd\\|even\\|lower\\|upper\\)\\'"
             expression)
            (list 'test (match-string 2 expression)
                  (nl-llm-jinja--parse-expression (match-string 1 expression)))
          (if (string-prefix-p "not " expression)
            (list 'not (nl-llm-jinja--parse-expression (substring expression 4)))
          (let* ((parts (split-string expression "[[:space:]]*|[[:space:]]*"))
                 (base (string-trim (car parts)))
                 (literal
                  (cond ((equal base "true") (cons t t))
                        ((equal base "false") (cons t :false))
                        ((equal base "none") (cons t nil))
                        ((string-match-p "\\`-?[0-9]+\\(?:\\.[0-9]+\\)?\\'" base)
                         (cons t (string-to-number base)))
                        ((and (> (length base) 1)
                              (memq (aref base 0) '(39 34))
                              (eq (aref base 0) (aref base (1- (length base)))))
                         (cons t (substring base 1 -1)))))
                 (node
                  (cond
                   ((and (>= (length base) 2) (eq (aref base 0) ?\()
                         (eq (aref base (1- (length base))) ?\)))
                    (cons 'tuple
                          (mapcar #'nl-llm-jinja--parse-expression
                                  (nl-llm-jinja--split-arguments
                                   (substring base 1 -1)))))
                   ((string-match "\\`range[[:space:]]*(\\(.*\\))\\'" base)
                    (list 'call "range"
                          (unless (string-empty-p (string-trim (match-string 1 base)))
                            (mapcar #'nl-llm-jinja--parse-argument
                                    (nl-llm-jinja--split-arguments
                                     (match-string 1 base))))))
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
                               (unless (string-match
                                        "\\`[[:space:]]*\\([\"'][^\"']*[\"']\\)[[:space:]]*:[[:space:]]*\\(.+\\)\\'"
                                        part)
                                 (error "Unsupported Jinja mapping item: %s" part))
                               (cons (nl-llm-jinja--parse-expression
                                      (match-string 1 part))
                                     (nl-llm-jinja--parse-expression
                                      (match-string 2 part))))
                             (nl-llm-jinja--split-arguments
                              (substring base 1 -1))))))
                   (literal (list 'literal (cdr literal)))
                   (t (cons 'var (nl-llm-jinja--parse-path base))))))
            (if (cdr parts)
                (list 'filters node (mapcar #'nl-llm-jinja--parse-filter
                                            (cdr parts)))
              node)))))))))

(defun nl-llm-jinja--parse-filter (source)
  "Compile a filter SOURCE with optional simple positional arguments."
  (let ((source (string-trim source)))
    (if (string-match
         "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*(\\(.*\\))\\'"
         source)
        (let ((name (match-string 1 source))
              (arguments (match-string 2 source)))
          (list name
                (unless (string-empty-p (string-trim arguments))
                  (mapcar #'nl-llm-jinja--parse-argument
                          (nl-llm-jinja--split-arguments arguments)))))
      (list source nil))))

(defun nl-llm-jinja--parse-argument (source)
  "Compile positional or keyword argument SOURCE."
  (if (string-match
       "\\`\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]*=[[:space:]]*\\(.+\\)\\'"
       source)
      (list 'kw (match-string 1 source)
            (nl-llm-jinja--parse-argument-value (match-string 2 source)))
    (nl-llm-jinja--parse-argument-value source)))

(defun nl-llm-jinja--parse-argument-value (source)
  "Compile an argument SOURCE, including tuple literals."
  (let ((source (string-trim source)))
    (if (and (> (length source) 1)
             (eq (aref source 0) ?\()
             (eq (aref source (1- (length source))) ?\)))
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
    (push (string-trim (substring source start)) parts)
    (nreverse parts)))

(defalias 'nl-llm-jinja--expression #'nl-llm-jinja--parse-expression)

(defun nl-llm-jinja--lex (template)
  "Tokenize TEMPLATE into text, expression, and statement nodes."
  (let ((position 0)
        (length (length template))
        (tokens nil))
    (while (< position length)
      (let* ((expression-open (string-match "{{" template position))
             (statement-open (string-match "{%" template position))
             (open (cond ((null expression-open) statement-open)
                         ((null statement-open) expression-open)
                         ((< expression-open statement-open) expression-open)
                         (t statement-open))))
        (if (null open)
            (progn
              (push (cons 'text (substring template position)) tokens)
              (setq position length))
          (let* ((statement (eq (aref template (1+ open)) ?%))
                 (delimiter (if statement "%}" "}}"))
                 (trim-left (and (< (+ open 2) length)
                                 (eq (aref template (+ open 2)) ?-)))
                 (content-start (+ open (if trim-left 3 2)))
                 (close-trim (string-match
                              (regexp-quote (concat "-" delimiter))
                              template content-start))
                 (close-normal (string-match (regexp-quote delimiter)
                                             template content-start))
                 (close (cond ((null close-normal) close-trim)
                              ((null close-trim) close-normal)
                              ((< close-trim close-normal) close-trim)
                              (t close-normal)))
                 (trim-right (and close-trim (= close close-trim))))
            (when (> open position)
              (let ((text (substring template position open)))
                (push (cons 'text (if trim-left
                                      (string-trim-right text)
                                    text)) tokens)))
            (unless close
              (error "Unclosed Jinja %s at byte %d"
                     (if statement "statement" "expression") open))
            (let ((content (string-trim
                            (substring template content-start close))))
              (push (if statement (cons 'stmt content)
                      (nl-llm-jinja--expression content)) tokens))
            (setq position (+ close (if trim-right 3 2)))
            (when trim-right
              (while (and (< position length)
                          (memq (aref template position) '(32 9 10 13)))
                (setq position (1+ position))))))))
    (nreverse tokens)))

(defun nl-llm-jinja--tag-name (tag)
  "Return the statement name at the beginning of TAG."
  (car (split-string tag "[[:space:]]+" t)))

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
    (cond
     ((equal end-tag "elif")
      (let ((nested (nl-llm-jinja--parse-if-branches tokens next-index)))
        (setq else-body (list (list 'if (car nested) (cadr nested) (nth 2 nested)))
              next-index (nth 3 nested)
              end-tag (nth 4 nested)
              advance 0)))
     ((equal end-tag "else")
      (let ((else-result
             (nl-llm-jinja--parse-sequence
              tokens (1+ next-index) '("endif"))))
        (setq else-body (car else-result)
              next-index (nth 1 else-result)
              end-tag (nth 2 else-result)))))
    (list (nl-llm-jinja--expression expression) (car body-result)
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
                (error "Jinja if block has no endif"))
              (push (list 'if (car branches) (cadr branches) (nth 2 branches))
                    nodes)
              (setq index (nth 3 branches))))
           ((equal tag "for")
            (let* ((header (cdr token))
                   (matched (string-match
                             "\\`for[[:space:]]+\\([[:alpha:]_][[:alnum:]_]*\\)[[:space:]]+in[[:space:]]+\\(.+\\)\\'"
                             header)))
              (unless matched (error "Invalid Jinja for statement: %s" header))
              (let* ((name (match-string 1 header))
                     (expression (match-string 2 header))
                     (body-result (nl-llm-jinja--parse-sequence
                                   tokens (1+ index) '("endfor"))))
                (unless (equal (nth 2 body-result) "endfor")
                  (error "Jinja for block has no endfor"))
                (push (list 'for name (nl-llm-jinja--expression expression)
                            (car body-result))
                      nodes)
                (setq index (1+ (nth 1 body-result))))))
           (t (error "Unsupported Jinja statement: %s" (cdr token)))))))
    (list (nreverse nodes) index done)))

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

(defun nl-llm-jinja--member (value key)
  "Read KEY from VALUE, returning the missing sentinel when absent."
  (cond
   ((eq value nl-llm-jinja--missing) nl-llm-jinja--missing)
   ((hash-table-p value)
    (gethash (if (stringp key) key (number-to-string key))
             value nl-llm-jinja--missing))
   ((and (integerp key) (vectorp value) (not (stringp value)))
    (if (and (>= key 0) (< key (length value))) (aref value key)
      nl-llm-jinja--missing))
   ((and (integerp key) (listp value))
    (if (and (>= key 0) (< key (length value))) (nth key value)
      nl-llm-jinja--missing))
   ((listp value)
    (let ((pair (or (assoc-string (if (symbolp key) (symbol-name key) key) value)
                    (assq key value))))
      (if pair (cdr pair) nl-llm-jinja--missing)))
   (t nl-llm-jinja--missing)))

(defun nl-llm-jinja--resolve-path (path vars)
  "Resolve PATH in VARS."
  (let ((value (nl-llm-jinja--lookup (car path) vars)))
    (dolist (key (cdr path))
      (setq value (nl-llm-jinja--member value key)))
    value))

(defun nl-llm-jinja--filter (value name arguments)
  "Apply filter NAME with evaluated ARGUMENTS to VALUE."
  (pcase name
    ("abs" (if (numberp value) (abs value)
              (error "Jinja abs filter requires a number")))
    ("int"
     (let* ((keyword-default (assoc-string "default" arguments))
            (keyword-base (assoc-string "base" arguments))
            (positional (cl-remove-if #'consp arguments))
            (default (if keyword-default (cdr keyword-default)
                       (or (car positional) 0)))
            (base (if keyword-base (cdr keyword-base) (nth 1 positional))))
       (cond ((numberp value) (truncate value))
             ((eq value t) 1)
             ((or (null value) (eq value :false)) 0)
             ((stringp value)
              (if base
                  (or (nl-llm-jinja--parse-integer value base) default)
                (if (string-match
                     "\\`[[:space:]]*[-+]?[0-9]+\\(?:\\.[0-9]*\\)?\\(?:[eE][-+]?[0-9]+\\)?[[:space:]]*\\'"
                     value)
                    (truncate (string-to-number (match-string 0 value))) default)))
             (t default))))
    ("float"
     (let* ((keyword-default (assoc-string "default" arguments))
            (default (if keyword-default (cdr keyword-default)
                       (if (consp (car-safe arguments)) 0.0
                         (or (car arguments) 0.0)))))
       (cond ((numberp value) (float value))
             ((eq value t) 1.0)
             ((or (null value) (eq value :false)) 0.0)
             ((stringp value)
              (if (string-match
                   "\\`[[:space:]]*[-+]?[0-9]+\\(?:\\.[0-9]*\\)?\\(?:[eE][-+]?[0-9]+\\)?"
                   value)
                  (float (string-to-number (match-string 0 value))) default))
             (t default))))
    ((or "upper" "lower" "trim" "strip")
     (let ((string (nl-llm-jinja--string value)))
       (pcase name
         ("upper" (upcase string))
         ("lower" (downcase string))
         (_ (if (car arguments)
                (let ((characters
                       (string-to-list (nl-llm-jinja--string (car arguments))))
                      (start 0) (end (length string)))
                  (while (and (< start end)
                              (memq (aref string start) characters))
                    (setq start (1+ start)))
                  (while (and (> end start)
                              (memq (aref string (1- end)) characters))
                    (setq end (1- end)))
                  (substring string start end))
              (string-trim string))))))
    ("capitalize"
     (let ((string (downcase (nl-llm-jinja--string value))))
       (if (string-empty-p string) string
         (concat (upcase (substring string 0 1)) (substring string 1)))))
    ("title"
     (let ((start-word t))
       (mapconcat
        (lambda (character)
          (let ((text (char-to-string character)))
            (if (memq character '(32 9 10 13))
                (progn (setq start-word t) text)
              (prog1 (if start-word (upcase text) text)
                (setq start-word nil)))))
        (string-to-list (downcase (nl-llm-jinja--string value))) "")))
    ((or "length" "count")
     (cond ((stringp value) (length value))
           ((or (vectorp value) (listp value)) (length value))
           ((hash-table-p value) (hash-table-count value))
           (t (error "Jinja length filter requires a sequence or mapping"))))
    ((or "default" "d")
     (let* ((positional (cl-remove-if #'consp arguments))
            (fallback (car positional))
            (keyword-boolean (assoc-string "boolean" arguments))
            (boolean-arg (if keyword-boolean (cdr keyword-boolean)
                           (cadr positional)))
            (check-bool (and boolean-arg
                             (nl-llm-jinja--truthy-p boolean-arg))))
       (if (if check-bool (not (nl-llm-jinja--truthy-p value))
             (or (eq value nl-llm-jinja--missing) (null value)))
           fallback value)))
    ("join"
     (let* ((positional (cl-remove-if #'consp arguments))
            (keyword-delimiter (assoc-string "d" arguments))
            (keyword-attribute (assoc-string "attribute" arguments))
            (separator (if keyword-delimiter (cdr keyword-delimiter)
                         (or (car positional) "")))
            (attribute (if keyword-attribute (cdr keyword-attribute)
                         (cadr positional)))
            (sequence (cond ((vectorp value) (append value nil))
                            ((listp value) value)
                            (t (error "Jinja join filter requires a sequence")))))
       (mapconcat (lambda (item)
                    (nl-llm-jinja--string
                     (if attribute
                         (nl-llm-jinja--member item attribute)
                       item)))
                  sequence
                  (nl-llm-jinja--string separator))))
    ("replace"
     (let ((old (nl-llm-jinja--string (or (car arguments) "")))
           (new (nl-llm-jinja--string (or (cadr arguments) "")))
           (string (nl-llm-jinja--string value))
           (count (if (numberp (nth 2 arguments)) (nth 2 arguments) 0))
           (position 0) (replacements 0) (parts nil))
       (if (string-empty-p old)
           (progn
             (while (< position (length string))
               (when (or (<= count 0) (< replacements count))
                 (push new parts)
                 (setq replacements (1+ replacements)))
               (push (substring string position (1+ position)) parts)
               (setq position (1+ position)))
             (when (or (<= count 0) (< replacements count))
               (push new parts))
             (apply #'concat (nreverse parts)))
         (progn
           (while (and (or (<= count 0) (< replacements count))
                       (string-match (regexp-quote old) string position))
             (push (substring string position (match-beginning 0)) parts)
             (push new parts)
             (setq position (match-end 0)
                   replacements (1+ replacements)))
           (push (substring string position) parts)
           (apply #'concat (nreverse parts))))))
    ("reverse"
     (cond ((vectorp value) (vconcat (reverse (append value nil))))
           ((and (listp value) value) (nreverse (copy-sequence value)))
           ((null value) nil)
           (t (error "Jinja reverse filter requires a sequence"))))
    ((or "min" "max")
     (let* ((sequence (cond ((vectorp value) (append value nil))
                            ((listp value) value)
                            (t (error "Jinja %s filter requires a sequence" name))))
            (positional (cl-remove-if #'consp arguments))
            (case-keyword (assoc-string "case_sensitive" arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (case-sensitive (if case-keyword (nl-llm-jinja--truthy-p
                                              (cdr case-keyword))
                              (and (car positional)
                                   (nl-llm-jinja--truthy-p (car positional)))))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (cadr positional)))
            (result nl-llm-jinja--missing))
       (dolist (item sequence)
         (let* ((item-key (if attribute (nl-llm-jinja--member item attribute) item))
                (result-key (if (and attribute
                                     (not (eq result nl-llm-jinja--missing)))
                                (nl-llm-jinja--member result attribute) result))
                (item-key (if (and (stringp item-key) (not case-sensitive))
                              (downcase item-key) item-key))
                (result-key (if (and (stringp result-key) (not case-sensitive))
                                (downcase result-key) result-key)))
         (when (or (eq result nl-llm-jinja--missing)
                   (and (numberp item-key) (numberp result-key)
                        (if (equal name "min") (< item-key result-key)
                          (> item-key result-key)))
                   (and (stringp item-key) (stringp result-key)
                        (if (equal name "min") (string< item-key result-key)
                          (string< result-key item-key))))
           (setq result item))))
       result))
    ("sort"
     (let* ((sequence (cond ((vectorp value) (append value nil))
                            ((listp value) value)
                            (t (error "Jinja sort filter requires a sequence"))))
            (positional (cl-remove-if #'consp arguments))
            (reverse-keyword (assoc-string "reverse" arguments))
            (case-keyword (assoc-string "case_sensitive" arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (reverse (if reverse-keyword (nl-llm-jinja--truthy-p
                                          (cdr reverse-keyword))
                       (and (car positional)
                            (nl-llm-jinja--truthy-p (car positional)))))
            (case-sensitive (if case-keyword (nl-llm-jinja--truthy-p
                                              (cdr case-keyword))
                              (and (cadr positional)
                                   (nl-llm-jinja--truthy-p (cadr positional)))))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (nth 2 positional))))
       (vconcat
        (cl-stable-sort
         sequence
         (lambda (left right)
           (let ((a (if attribute (nl-llm-jinja--member left attribute) left))
                 (b (if attribute (nl-llm-jinja--member right attribute) right)))
             (when (and (stringp a) (stringp b) (not case-sensitive))
               (setq a (downcase a) b (downcase b)))
             (cond ((and (numberp a) (numberp b))
                    (if reverse (> a b) (< a b)))
                   ((and (stringp a) (stringp b))
                    (if reverse (string< b a) (string< a b)))
                   (t (error "Jinja sort requires comparable values")))))))))
    ("sum"
     (let* ((sequence (cond ((vectorp value) (append value nil))
                            ((listp value) value)
                            (t (error "Jinja sum filter requires a sequence"))))
            (positional (cl-remove-if #'consp arguments))
            (attribute-keyword (assoc-string "attribute" arguments))
            (start-keyword (assoc-string "start" arguments))
            (attribute (if attribute-keyword (cdr attribute-keyword)
                         (car positional)))
            (start (if start-keyword (cdr start-keyword)
                     (or (cadr positional) 0)))
            (total start))
       (dolist (item sequence)
         (let ((number (if attribute
                           (nl-llm-jinja--member item attribute)
                         item)))
           (unless (numberp number)
             (error "Jinja sum filter requires numeric values"))
           (setq total (+ total number))))
       total))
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
    ((or "string" "safe") (nl-llm-jinja--string value))
    ("indent"
     (let* ((width-arg (or (assoc-string "width" arguments) (nth 0 arguments)))
            (first-arg (or (assoc-string "first" arguments) (nth 1 arguments)))
            (blank-arg (or (assoc-string "blank" arguments) (nth 2 arguments)))
            (width (if (consp width-arg) (cdr width-arg) width-arg))
            (first (and first-arg
                        (nl-llm-jinja--truthy-p
                         (if (consp first-arg) (cdr first-arg) first-arg))))
            (blank (and blank-arg
                        (nl-llm-jinja--truthy-p
                         (if (consp blank-arg) (cdr blank-arg) blank-arg))))
            (indent (cond ((integerp width) (make-string (max 0 width) ?\s))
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
     (let ((ensure-ascii nil) (sort-keys nil) (indent nil) (separators nil)
           (position 0))
       (dolist (argument arguments)
         (if (consp argument)
             (pcase (car argument)
               ("ensure_ascii" (setq ensure-ascii (cdr argument)))
               ("sort_keys" (setq sort-keys (cdr argument)))
               ("indent" (setq indent (cdr argument)))
               ("separators" (setq separators (cdr argument))))
           (pcase position
             (0 (setq ensure-ascii argument))
             (1 (setq indent argument))
             (2 (setq separators argument))
             (3 (setq sort-keys argument)))
           (setq position (1+ position))))
       (let ((json (nl-llm-jinja--json value ensure-ascii sort-keys)))
         (when separators
           (setq json (nl-llm-jinja--json-separators json separators)))
         (if (and (integerp indent) (>= indent 0))
             (nl-llm-jinja--json-indent json indent)
           json))))
    (_ (error "Unknown Jinja filter: %s" name))))

(defun nl-llm-jinja--parse-integer (string base)
  "Parse STRING as an integer using Jinja integer BASE semantics."
  (unless (and (integerp base) (or (= base 0) (<= 2 base 36)))
    (error "Jinja int base must be 0 or between 2 and 36"))
  (let* ((string (string-trim string))
         (sign (if (and (> (length string) 0)
                        (memq (aref string 0) '(?+ ?-)))
                   (prog1 (if (= (aref string 0) ?-) -1 1)
                     (setq string (substring string 1)))
                 1))
         (radix base))
    (when (= radix 0)
      (setq radix 10)
      (when (and (> (length string) 2) (= (aref string 0) ?0))
        (pcase (downcase (substring string 1 2))
          ("x" (setq radix 16 string (substring string 2)))
          ("o" (setq radix 8 string (substring string 2)))
          ("b" (setq radix 2 string (substring string 2))))))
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
        (when valid (* sign number))))))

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
               (_ (cond ((< character 32) (format "\\u%04x" character))
                        ((and ensure-ascii (> character #x7f))
                         (if (> character #xffff)
                             (let ((code (- character #x10000)))
                               (concat (format "\\u%04x" (+ #xd800 (ash code -10)))
                                       (format "\\u%04x" (+ #xdc00 (logand code #x3ff)))))
                           (format "\\u%04x" character)))
                        (t (char-to-string character))))))
           (string-to-list string) "")
          "\""))

(defun nl-llm-jinja--json (value &optional ensure-ascii sort-keys)
  "Serialize VALUE with the default spacing used by llama.cpp tojson."
  (cond
   ((eq value :false) "false")
   ((eq value t) "true")
   ((null value) "null")
   ((numberp value) (number-to-string value))
   ((stringp value) (nl-llm-jinja--json-string value ensure-ascii))
   ((hash-table-p value)
    (let (pairs)
      (maphash (lambda (key item)
                 (push (cons key item) pairs)) value)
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
                            (if (symbolp (car pair)) (symbol-name (car pair))
                              (car pair)) ensure-ascii) ": "
                           (nl-llm-jinja--json (cdr pair) ensure-ascii sort-keys)))
                 pairs ", ") "}")))
   ((vectorp value)
    (concat "[" (mapconcat (lambda (item)
                             (nl-llm-jinja--json item ensure-ascii sort-keys))
                           (append value nil) ", ") "]"))
   ((listp value)
    (concat "[" (mapconcat (lambda (item)
                             (nl-llm-jinja--json item ensure-ascii sort-keys))
                           value ", ") "]"))
   (t (error "Unsupported value for Jinja tojson"))))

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

(defun nl-llm-jinja--eval (expression vars)
  "Evaluate compiled EXPRESSION in VARS."
  (pcase (car-safe expression)
    ('var (nl-llm-jinja--resolve-path (cdr expression) vars))
    ('literal (cadr expression))
    ('tuple (vconcat (mapcar (lambda (item)
                               (nl-llm-jinja--eval item vars))
                             (cdr expression))))
    ('list (vconcat (mapcar (lambda (item)
                              (nl-llm-jinja--eval item vars))
                            (cdr expression))))
    ('mapping
     (or (mapcar (lambda (pair)
                   (cons (nl-llm-jinja--eval (car pair) vars)
                         (nl-llm-jinja--eval (cdr pair) vars)))
                 (cdr expression))
         (make-hash-table :test 'equal)))
    ('call
     (let ((arguments (mapcar (lambda (argument)
                                (nl-llm-jinja--eval argument vars))
                              (nth 2 expression))))
       (unless (equal (cadr expression) "range")
         (error "Unknown Jinja function: %s" (cadr expression)))
       (unless (<= 1 (length arguments) 3)
         (error "Jinja range expects one to three arguments"))
       (unless (cl-every #'integerp arguments)
         (error "Jinja range arguments must be integers"))
       (let* ((start (if (= (length arguments) 1) 0 (car arguments)))
              (stop (if (= (length arguments) 1) (car arguments) (cadr arguments)))
              (step (if (= (length arguments) 3) (nth 2 arguments) 1)))
         (when (= step 0) (error "Jinja range step cannot be zero"))
         (vconcat (if (> step 0)
                      (cl-loop for index from start below stop by step collect index)
                    (cl-loop for index from start above stop by (- step) collect index))))))
    ('kw (cons (cadr expression)
               (nl-llm-jinja--eval (nth 2 expression) vars)))
    ('test
     (let ((value (nl-llm-jinja--eval (nth 2 expression) vars)))
       (if (pcase (cadr expression)
             ("defined" (not (eq value nl-llm-jinja--missing)))
             ("undefined" (eq value nl-llm-jinja--missing))
             ("none" (null value))
             ("number" (numberp value))
             ("integer" (integerp value))
             ("float" (floatp value))
             ("string" (stringp value))
             ("lower" (and (stringp value) (equal value (downcase value))))
             ("upper" (and (stringp value) (equal value (upcase value))))
             ("mapping" (or (hash-table-p value)
                            (and (consp value) (consp (car value)))))
             ("sequence" (or (stringp value) (vectorp value)
                             (and (listp value)
                                  (not (and (consp value)
                                            (consp (car value)))))))
             ("iterable" (or (eq value nl-llm-jinja--missing)
                             (stringp value) (vectorp value)
                             (hash-table-p value)
                             (and (listp value) value)))
             ("true" (eq value t))
             ("false" (eq value :false))
             ("odd" (and (integerp value) (/= (% value 2) 0)))
             ("even" (and (integerp value) (= (% value 2) 0)))
             ("divisibleby"
              (let ((divisor (nl-llm-jinja--eval (nth 3 expression) vars)))
                (and (integerp value) (integerp divisor) (/= divisor 0)
                     (= (% value divisor) 0))))
             ((or "equalto" "sameas")
              (equal value (nl-llm-jinja--eval (nth 3 expression) vars))))
           t :false)))
    ('filters
     (let ((value (nl-llm-jinja--eval (nth 1 expression) vars)))
       (dolist (filter (nth 2 expression))
         (setq value
               (nl-llm-jinja--filter
                value (car filter)
                (mapcar (lambda (argument)
                          (nl-llm-jinja--eval argument vars))
                        (cadr filter)))))
       value))
    ('not
     (if (nl-llm-jinja--truthy-p (nl-llm-jinja--eval (cadr expression) vars))
         :false t))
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
       (cond
        ((equal operator "and") (if right right :false))
        ((equal operator "or") right)
        ((equal operator "==") (if (equal left right) t :false))
        ((equal operator "!=") (if (equal left right) :false t))
        ((equal operator "~") (concat (nl-llm-jinja--string left)
                                       (nl-llm-jinja--string right)))
        ((equal operator "+") (+ left right))
        ((equal operator "-") (- left right))
        ((equal operator "*") (* left right))
        ((equal operator "/") (/ (float left) right))
        ((equal operator "//") (floor left right))
        ((equal operator "%") (% left right))
        ((equal operator ">") (if (> left right) t :false))
        ((equal operator "<") (if (< left right) t :false))
        ((equal operator ">=") (if (>= left right) t :false))
        ((equal operator "<=") (if (<= left right) t :false))
        ((or (equal operator "in") (equal operator "not in"))
         (let ((found (cond ((stringp right)
                            (and (stringp left)
                                 (string-match-p (regexp-quote left) right)))
                           ((vectorp right) (member left (append right nil)))
                           ((listp right) (member left right))
                           (t nil))))
           (if (if (equal operator "in") found (not found)) t :false)))
        (t (error "Unsupported Jinja operator: %s" operator)))))
    (_ nl-llm-jinja--missing)))

(defun nl-llm-jinja--truthy-p (value)
  "Return Jinja truthiness for VALUE."
  (not (or (null value) (eq value :false) (eq value nl-llm-jinja--missing)
           (and (numberp value) (= value 0))
           (and (stringp value) (string-empty-p value))
           (and (or (listp value) (vectorp value))
                (= (length value) 0)))))

(defun nl-llm-jinja--bind (vars name value)
  "Return a context like VARS with NAME bound to VALUE."
  (cond
   ((hash-table-p vars)
    (let ((copy (copy-hash-table vars)))
      (puthash name value copy)
      copy))
   ((and (listp vars) (keywordp (car-safe vars)))
    (let ((copy (copy-sequence vars)))
      (plist-put copy (intern (concat ":" name)) value)))
   (t (cons (cons name value) vars))))

(defun nl-llm-jinja--hash-keys (table)
  "Return the keys of hash TABLE in iteration order."
  (let (keys)
    (maphash (lambda (key _value) (push key keys)) table)
    (nreverse keys)))

(defun nl-llm-jinja--render-nodes (nodes vars)
  "Render compiled NODES in VARS."
  (mapconcat
   (lambda (node)
     (pcase (car node)
       ('text (cdr node))
       ((or 'var 'literal 'filters 'binary 'not 'test 'call)
        (nl-llm-jinja--string (nl-llm-jinja--eval node vars)))
       ('if
        (nl-llm-jinja--render-nodes
         (if (nl-llm-jinja--truthy-p (nl-llm-jinja--eval (nth 1 node) vars))
             (nth 2 node) (nth 3 node)) vars))
       ('for
        (let* ((items (nl-llm-jinja--eval (nth 2 node) vars))
               (sequence (cond ((stringp items)
                                (mapcar #'char-to-string (string-to-list items)))
                               ((hash-table-p items) (nl-llm-jinja--hash-keys items))
                               ((listp items) items)
                               ((vectorp items) (append items nil))
                               (t nil))))
          (let ((length (length sequence)))
            (mapconcat
             #'identity
             (cl-loop for item in sequence
                      for index from 0
                      collect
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
                             (local (nl-llm-jinja--bind vars (nth 1 node) item)))
                        (nl-llm-jinja--render-nodes
                         (nth 3 node) (nl-llm-jinja--bind local "loop" loop-info))))
             ""))))
       (_ (error "Invalid compiled Jinja node"))))
   nodes ""))

(defun nl-llm-jinja--string (value)
  "Return Jinja's display string for VALUE in the supported scalar subset."
  (cond ((eq value nl-llm-jinja--missing) "")
        ((eq value t) "True")
        ((eq value :false) "False")
        ((null value) "")
        ((stringp value) value)
        ((numberp value) (number-to-string value))
        (t (format "%s" value))))

(defun nl-llm-jinja-render (compiled vars)
  "Render COMPILED with VARS and return the resulting string."
  (unless (and (vectorp compiled)
               (or (= (length compiled) 0)
                   (consp (aref compiled 0))))
    (error "Invalid compiled Jinja template"))
  (nl-llm-jinja--render-nodes compiled vars))

(provide 'nl-llm-jinja)

;;; nl-llm-jinja.el ends here

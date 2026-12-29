;;; nl-llm-schema.el --- JSON Schema to GBNF -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'json)
(require 'cl-lib)
(require 'nl-llm-regex)

(defvar nl-llm-schema--root nil
  "Root schema used to resolve local JSON Schema references.")

(defun nl-llm-schema--get (schema key)
  "Return KEY from alist or hash table SCHEMA."
  (cond
   ((hash-table-p schema) (gethash key schema))
   ((and (listp schema) (consp (car-safe schema)))
    (cdr (assoc-string key schema)))
   (t nil)))

(defun nl-llm-schema--resolve-ref (reference)
  "Resolve local REFERENCE against `nl-llm-schema--root'."
  (unless (and (stringp reference) (string-prefix-p "#/" reference))
    (error "Only local JSON Schema references are supported"))
  (let ((target nl-llm-schema--root)
        (parts (split-string (substring reference 2) "/")))
    (dolist (part parts)
      (setq part (replace-regexp-in-string "~1" "/"
                                           (replace-regexp-in-string "~0" "~" part t t)
                                           t t))
      (setq target
            (cond
             ((and (listp target) (consp (car-safe target))
                   (or (symbolp (caar target)) (stringp (caar target))))
              (nl-llm-schema--get target part))
             ((and (listp target) (string-match-p "\\`[0-9]+\\'" part))
              (nth (string-to-number part) target))
             (t nil))))
    (unless target (error "Unresolved JSON Schema reference: %s" reference))
    target))

(defun nl-llm-schema--literal (value)
  "Return VALUE encoded as a JSON string inside a GBNF literal."
  (let ((json-text (json-encode value)))
    (concat "\"" (replace-regexp-in-string
                    "[\\\"]" (lambda (match) (concat "\\" match))
                    json-text t t) "\"")))

(defun nl-llm-schema--digit-range (from to)
  "Format inclusive digit range FROM through TO."
  (if (= from to) (format "[%c]" from) (format "[%c-%c]" from to)))

(defun nl-llm-schema--more-digits (minimum maximum)
  "Format a digit sequence with MINIMUM and MAXIMUM digits."
  (concat "[0-9]"
          (unless (and (= minimum 1) (= maximum 1))
            (format "{%d%s%s}" minimum
                    (if (= minimum maximum) "" ",")
                    (if (= minimum maximum) "" (number-to-string maximum))))))

(cl-defun nl-llm-schema--integer-range (minimum maximum
                                                &optional (decimals 16)
                                                (top-level t))
  "Return b13726 GBNF for inclusive integer MINIMUM through MAXIMUM.
Nil MINIMUM or MAXIMUM means the signed 64-bit limit is unbounded."
  (let ((has-min (numberp minimum))
        (has-max (numberp maximum)))
    (cond
     ((and has-min has-max)
      (cond
       ((and (< minimum 0) (< maximum 0))
        (concat "\"-\" ("
                (nl-llm-schema--integer-range (- maximum) (- minimum)
                                               decimals t) ")"))
       ((< minimum 0)
        (concat "\"-\" ("
                (nl-llm-schema--integer-range 0 (- minimum) decimals t)
                ") | "
                (nl-llm-schema--integer-range 0 maximum decimals t)))
       (t
        (let* ((min-text (number-to-string minimum))
               (max-text (number-to-string maximum))
               (min-length (length min-text))
               (max-length (length max-text))
               (ranges nil))
          (when (> minimum maximum) (error "Integer range is empty"))
          (while (< min-length max-length)
            (push (nl-llm-schema--uniform-range
                   min-text (make-string min-length ?9)) ranges)
            (setq min-text (concat "1" (make-string min-length ?0))
                  min-length (1+ min-length)))
          (push (nl-llm-schema--uniform-range min-text max-text) ranges)
          (mapconcat #'identity (nreverse ranges) " | ")))))
     (has-min
      (nl-llm-schema--integer-min minimum decimals top-level))
     (has-max
      (if (>= maximum 0)
          (concat (if top-level
                      (concat "\"-\" [1-9] "
                              (nl-llm-schema--more-digits 0
                                                          (max 1 (1- decimals)))
                              " | ") "")
                  (nl-llm-schema--integer-range 0 maximum decimals t))
        (concat "\"-\" ("
                (nl-llm-schema--integer-range (- maximum) nil decimals nil) ")")))
     (t (error "At least one integer bound is required")))))

(defun nl-llm-schema--uniform-range (from to)
  "Return the reference decimal grammar for equal-length FROM through TO."
  (let ((index 0) (length (length from)) parts)
    (while (and (< index length) (= (aref from index) (aref to index)))
      (setq index (1+ index)))
    (when (> index 0)
      (setq parts (append parts (list (concat "\"" (substring from 0 index) "\"")))))
    (when (< index length)
      (when (> index 0) (setq parts (append parts (list " "))))
      (let* ((remaining (- length index 1))
             (from-digit (aref from index))
             (to-digit (aref to index)))
        (if (> remaining 0)
            (let* ((from-tail (substring from (1+ index)))
                   (to-tail (substring to (1+ index)))
                   (zeros (make-string remaining ?0))
                   (nines (make-string remaining ?9))
                   (to-reached nil)
                   (body nil))
              (if (equal from-tail zeros)
                  (setq body
                        (concat (nl-llm-schema--digit-range
                                 from-digit (1- to-digit)) " "
                                (nl-llm-schema--more-digits remaining remaining)))
                (setq body
                      (concat "[" (char-to-string from-digit) "] ("
                              (nl-llm-schema--uniform-range from-tail nines) ")"))
                (when (< from-digit (1- to-digit))
                  (setq body
                        (concat body " | "
                                (nl-llm-schema--digit-range
                                 (1+ from-digit)
                                 (if (equal to-tail nines) to-digit (1- to-digit)))
                                " " (nl-llm-schema--more-digits
                                     remaining remaining)))
                  (when (equal to-tail nines) (setq to-reached t))))
              (unless to-reached
                (setq body
                      (concat body " | "
                              (nl-llm-schema--digit-range to-digit to-digit) " "
                              (nl-llm-schema--uniform-range zeros to-tail))))
              (setq parts (append parts (list (concat "(" body ")")))))
          (setq parts (append parts
                              (list (nl-llm-schema--digit-range
                                     from-digit to-digit)))))))
    (apply #'concat parts)))

(defun nl-llm-schema--integer-min (minimum decimals top-level)
  "Return unbounded integer grammar at least MINIMUM."
  (let ((less (max (1- decimals) 1)))
    (cond
     ((< minimum 0)
      (concat "\"-\" ("
              (nl-llm-schema--integer-range nil (- minimum) decimals nil)
              ") | [0] | [1-9] "
              (nl-llm-schema--more-digits 0 (max 1 (1- decimals)))))
     ((= minimum 0)
      (if top-level
          (concat "[0] | [1-9] " (nl-llm-schema--more-digits 0 less))
        (nl-llm-schema--more-digits 1 decimals)))
     ((<= minimum 9)
      (let* ((digit (+ ?0 minimum)) (start (if top-level ?1 ?0)))
        (concat (if (> digit start)
                    (concat (nl-llm-schema--digit-range start (1- digit)) " "
                            (nl-llm-schema--more-digits 1 less) " | ") "")
                (nl-llm-schema--digit-range digit ?9) " "
                (nl-llm-schema--more-digits 0 less))))
     (t
      (let* ((digits (number-to-string minimum))
             (length (length digits))
             (first (aref digits 0))
             (rest (string-to-number (substring digits 1))))
        (concat (if (> first ?1)
                    (concat (nl-llm-schema--digit-range
                             (if top-level ?1 ?0) (1- first)) " "
                            (nl-llm-schema--more-digits length less) " | ") "")
                (nl-llm-schema--digit-range first first) " ("
                (nl-llm-schema--integer-min rest less nil) ")"
                (if (< first ?9)
                    (concat " | " (nl-llm-schema--digit-range (1+ first) ?9)
                            " " (nl-llm-schema--more-digits (1- length) less))
                  "")))))))

(defun nl-llm-schema--not-strings (strings rules)
  "Return the reference grammar for a string not in STRINGS.
Add the required `char' production to RULES."
  (let ((root (vector nil nil)))
    (dolist (string strings)
      (let ((node root))
        (dolist (character (string-to-list string))
          (let ((child (cdr (assq character (aref node 1)))))
            (unless child
              (setq child (vector nil nil))
              (aset node 1 (cons (cons character child) (aref node 1))))
            (setq node child)))
        (aset node 0 t)))
    (let ((char-rule (nl-llm-schema--add-primitive rules "char")))
      (cl-labels
          ((class-char (character)
             (if (memq character '(?\" ?\\ ?\] ?-))
                 (concat "\\" (char-to-string character))
               (char-to-string character)))
           (walk (node)
             (let* ((children (sort (copy-sequence (aref node 1))
                                    (lambda (left right) (< (car left) (car right)))))
                    (parts nil)
                    (rejects (apply #'concat
                                    (mapcar (lambda (pair) (class-char (car pair)))
                                            children))))
               (dolist (pair children)
                 (let ((character (car pair)) (child (cdr pair)))
                   (push (concat "[" (class-char character) "] "
                                 (if (aref child 1)
                                     (concat "(" (walk child) ")")
                                   (concat char-rule "+"))) parts)))
               (when children
                 (push (concat "[^\"" rejects "] " char-rule "*") parts))
               (mapconcat #'identity (nreverse parts) " | "))))
        (let ((body (walk root)))
          (concat "[\"] ( " body " )"
                  (if (aref root 0) "" "?") " [\"]"))))))

(defun nl-llm-schema--qualified-name (parent name)
  "Return NAME qualified below PARENT, avoiding reserved primitive names."
  (let* ((base (if (equal parent "root") ""
                 (replace-regexp-in-string "-\\'" "" parent)))
         (candidate (if (equal base "") name (concat base "-" name))))
    candidate))

(defconst nl-llm-schema--space-rule
  "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}"
  "JSON whitespace production from llama.cpp b13726.")

(defconst nl-llm-schema--primitive-rules
  '(("boolean" . ("(\"true\" | \"false\")"))
    ("decimal-part" . ("[0-9]{1,16}"))
    ("integral-part" . ("[0] | [1-9] [0-9]{0,15}"))
    ("integer" . ("(\"-\"? integral-part)" "integral-part"))
    ("number" . ("(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?"
                  "integral-part" "decimal-part"))
    ("null" . ("\"null\""))
    ("array" . ("\"[\" space ( value (\",\" space value)* )? space \"]\"" "value"))
    ("object" . ("\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"" "string" "value"))
    ("value" . ("object | array | string | number | boolean | null" "object" "array" "string" "number" "boolean" "null"))
    ("char" . ("[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})"))
    ("string" . ("\"\\\"\" char* \"\\\"\"" "char")))
  "Primitive productions used by the JSON Schema converter.")

(defun nl-llm-schema--add-rule (rules name value)
  "Add NAME with VALUE to RULES and return the final safe name."
  (let ((safe (replace-regexp-in-string "[^A-Za-z0-9-]+" "-" name))
        (suffix 0))
    (while (and (gethash safe rules) (not (equal (gethash safe rules) value)))
      (setq safe (concat (replace-regexp-in-string "[0-9]+\\'" "" safe)
                         (number-to-string suffix))
            suffix (1+ suffix)))
    (puthash safe value rules)
    safe))

(defun nl-llm-schema--add-primitive (rules name &optional rule-name)
  "Add primitive NAME under RULE-NAME and add dependencies to RULES."
  (let ((definition (assoc-string name nl-llm-schema--primitive-rules))
        (rule-name (or rule-name name)))
    (unless definition (error "Unknown JSON Schema primitive: %s" name))
    (let ((parts (cdr definition)))
      (nl-llm-schema--add-rule rules rule-name (car parts))
      (dolist (dependency (cdr parts))
        (unless (gethash dependency rules)
          (nl-llm-schema--add-primitive rules dependency))))
    rule-name))

(defun nl-llm-schema--format-rules (rules)
  "Format RULES in the sorted order used by llama.cpp."
  (let (names)
    (maphash (lambda (name _value) (push name names)) rules)
    (setq names (sort names #'string<))
    (mapconcat (lambda (name) (format "%s ::= %s\n" name (gethash name rules)))
               names "")))

(defun nl-llm-schema--repetition (item minimum maximum &optional separator)
  "Format repeated ITEM with bounds and optional SEPARATOR."
  (let ((has-maximum (numberp maximum)))
    (when (and has-maximum (> minimum maximum)) (setq maximum minimum))
    (cond
     ((and has-maximum (= maximum 0)) "")
     ((and has-maximum (= minimum 0) (= maximum 1)) (concat item "?"))
     ((null separator)
      (cond ((and (= minimum 1) (not has-maximum)) (concat item "+"))
            ((and (= minimum 0) (not has-maximum)) (concat item "*"))
            (t (format "%s{%d,%s}" item minimum
                       (if has-maximum (number-to-string maximum) "")))))
     (t
      (let* ((inner (nl-llm-schema--repetition
                     (format "(%s %s)" separator item)
                     (if (= minimum 0) 0 (1- minimum))
                     (if has-maximum (1- maximum) nil)))
             (body (format "%s %s" item inner)))
        (if (= minimum 0) (concat "(" body ")?") body))))))

(defun nl-llm-schema--visit (schema name rules)
  "Convert supported SCHEMA to a production in RULES under NAME."
  (let ((type (nl-llm-schema--get schema "type")))
    (cond
     ((and (listp schema) (assoc-string "const" schema))
      (nl-llm-schema--add-rule rules name
                               (nl-llm-schema--literal
                                (nl-llm-schema--get schema "const"))))
     ((nl-llm-schema--get schema "$ref")
      (let* ((reference (nl-llm-schema--get schema "$ref"))
             (ref-name (concat "ref-"
                               (replace-regexp-in-string "[^A-Za-z0-9-]+" "-"
                                                         (substring reference 2))))
             (target (nl-llm-schema--resolve-ref reference)))
        (let ((target-type (nl-llm-schema--get target "type")))
          (if (member target-type '("string" "number" "integer" "boolean" "null"))
              (progn
                (nl-llm-schema--add-primitive rules target-type)
                (nl-llm-schema--add-rule rules name target-type))
            (unless (gethash ref-name rules)
              (nl-llm-schema--visit target ref-name rules))
            (nl-llm-schema--add-rule rules name ref-name)))))
     ((nl-llm-schema--get schema "enum")
      (let ((values (nl-llm-schema--get schema "enum")))
        (nl-llm-schema--add-rule
         rules name (concat "(" (mapconcat #'nl-llm-schema--literal values " | ") ")"))))
     ((nl-llm-schema--get schema "anyOf")
      (let ((alternatives (nl-llm-schema--get schema "anyOf")) (names nil) (index 0))
        (dolist (alternative alternatives)
          (let* ((alt-type (nl-llm-schema--get alternative "type"))
                 (alt-name (if (member alt-type '("string" "number" "integer"
                                                  "boolean" "null"))
                               (progn (nl-llm-schema--add-primitive rules alt-type)
                                      alt-type)
                             (if (equal name "root")
                                 (format "alternative-%d" index)
                               (format "%s-%d" name index)))))
            (unless (member alt-type '("string" "number" "integer"
                                       "boolean" "null"))
              (nl-llm-schema--visit alternative alt-name rules))
            (push alt-name names)
            (setq index (1+ index))))
        (nl-llm-schema--add-rule rules name
                                 (mapconcat #'identity (nreverse names) " | "))))
     ((nl-llm-schema--get schema "allOf")
      (let* ((components (nl-llm-schema--get schema "allOf"))
             (resolved (mapcar (lambda (component)
                                 (let ((reference (nl-llm-schema--get component "$ref")))
                                   (if reference
                                       (nl-llm-schema--resolve-ref reference)
                                     component))) components))
             (types (mapcar (lambda (component)
                              (nl-llm-schema--get component "type")) resolved)))
        (cond
         ((and (= (length resolved) 1)
               (not (nl-llm-schema--get (car resolved) "enum")))
          (nl-llm-schema--visit (car resolved) name rules))
         ((or (cl-some (lambda (component)
                         (nl-llm-schema--get component "properties")) resolved)
              (cl-some (lambda (component)
                         (nl-llm-schema--get component "anyOf")) components))
          (let ((properties nil) (required nil))
            (dolist (component components)
              (let ((alternatives (nl-llm-schema--get component "anyOf")))
                (if alternatives
                    (dolist (alternative alternatives)
                      (let* ((reference (nl-llm-schema--get alternative "$ref"))
                             (target (if reference
                                         (nl-llm-schema--resolve-ref reference)
                                       alternative)))
                        (setq properties
                              (append properties
                                      (nl-llm-schema--get target "properties")))))
                  (let* ((reference (nl-llm-schema--get component "$ref"))
                         (target (if reference
                                     (nl-llm-schema--resolve-ref reference)
                                   component)))
                    (setq properties
                          (append properties (nl-llm-schema--get target "properties"))
                          required
                          (append required
                                  (mapcar (lambda (property)
                                            (if (symbolp (car property))
                                                (symbol-name (car property))
                                              (car property)))
                                          (nl-llm-schema--get target "properties")))))))
              )
            (nl-llm-schema--visit
             `(("type" . "object") ("properties" . ,properties)
               ("required" . ,required) ("additionalProperties" . :false))
             name rules)))
         ((cl-every (lambda (type) (member type '("integer" "number"))) types)
          (let ((minimum nil) (maximum nil) (integer-p nil))
            (dolist (component resolved)
              (when (equal (nl-llm-schema--get component "type") "integer")
                (setq integer-p t)
                (let ((lo (nl-llm-schema--get component "minimum"))
                      (hi (nl-llm-schema--get component "maximum")))
                  (when lo (setq minimum (if minimum (max minimum lo) lo)))
                  (when hi (setq maximum (if maximum (min maximum hi) hi))))))
            (if integer-p
                (if (or minimum maximum)
                    (nl-llm-schema--add-rule
                     rules name
                     (concat "(" (nl-llm-schema--integer-range minimum maximum) ")"))
                  (nl-llm-schema--add-primitive rules "integer" name))
              (nl-llm-schema--add-primitive rules "number" name))))
         ((cl-every (lambda (component) (nl-llm-schema--get component "enum")) resolved)
          (let ((intersection nil) (first t))
            (dolist (component resolved)
              (let ((values (mapcar #'nl-llm-schema--literal
                                    (nl-llm-schema--get component "enum"))))
                (setq intersection
                      (if first values
                        (cl-remove-if-not (lambda (value) (member value values))
                                          intersection))
                      first nil)))
            (nl-llm-schema--add-rule
             rules name (concat "(" (mapconcat #'identity (sort intersection #'string<) " | ") ")"))))
         (t (error "Unsupported JSON Schema allOf")))))
     ((and (listp type) type)
      (let ((names nil) (index 0))
        (dolist (alternative type)
          (let* ((alt-name (if (equal alternative "null") "null"
                             (format "alternative-%d" index)))
                 (alt-schema (cons (cons "type" alternative)
                                   (cl-remove-if
                                    (lambda (entry) (equal (car entry) "type"))
                                    schema))))
            (if (equal alternative "null")
                (nl-llm-schema--add-primitive rules "null")
              (nl-llm-schema--visit alt-schema alt-name rules))
            (push alt-name names)
            (setq index (1+ index))))
        (nl-llm-schema--add-rule rules name
                                 (mapconcat #'identity (nreverse names) " | "))))
     ((equal type "integer")
      (let ((minimum (nl-llm-schema--get schema "minimum"))
            (maximum (nl-llm-schema--get schema "maximum")))
        (when (and (null minimum) (null maximum))
          (setq minimum nil maximum nil))
        (if (and (null minimum) (null maximum))
            (nl-llm-schema--add-primitive
             rules "integer" (if (equal name "root") "root" name))
          (nl-llm-schema--add-rule
           rules name (concat "(" (nl-llm-schema--integer-range minimum maximum) ")")))))
     ((member type '("boolean" "null" "number"))
      (nl-llm-schema--add-primitive
       rules type (if (equal name "root") "root" type)))
     ((or (equal type "array")
          (and (null type)
               (or (nl-llm-schema--get schema "items")
                   (nl-llm-schema--get schema "prefixItems"))))
      (let* ((items (nl-llm-schema--get schema "items"))
             (items-present (and (listp schema) (assoc-string "items" schema)))
             (prefix (nl-llm-schema--get schema "prefixItems"))
             (tuple (and (listp prefix) (consp prefix)
                         (consp (car-safe prefix))
                         (consp (caar prefix)) prefix))
             (item (or items prefix))
             (item-name (nl-llm-schema--get item "type"))
             (minimum (or (nl-llm-schema--get schema "minItems") 0))
             (maximum (nl-llm-schema--get schema "maxItems")))
        (if (and items-present (null (nl-llm-schema--get items "type")))
            (progn
              (nl-llm-schema--add-primitive rules "array")
              (nl-llm-schema--add-rule rules name
                                       "\"[\" space ( value (\",\" space value)* )? space \"]\""))
          (if tuple
            (let ((parts nil) (index 0))
              (dolist (tuple-item tuple)
                (let ((tuple-name (nl-llm-schema--get tuple-item "type")))
                  (unless (member tuple-name
                                  '("string" "boolean" "number" "integer" "null"))
                    (error "Unsupported tuple item schema"))
                  (nl-llm-schema--visit tuple-item tuple-name rules)
                  (push (if (= index 0) tuple-name
                          (concat "\",\" space " tuple-name)) parts)
                  (setq index (1+ index))))
              (nl-llm-schema--add-rule
               rules name (concat "\"[\" space " (mapconcat #'identity (nreverse parts) " ")
                                   " space \"]\"")))
          (unless (member item-name '("string" "boolean" "number" "integer" "null"))
            (unless (and (listp item-name) item-name
                         (cl-every (lambda (type)
                                     (member type '("string" "boolean" "number"
                                                    "integer" "null"))) item-name))
              (setq item-name "value")))
          (if (listp item-name)
              (progn
                (dolist (union-type item-name)
                  (nl-llm-schema--add-primitive rules union-type))
                (nl-llm-schema--add-rule
                 rules "item" (mapconcat #'identity item-name " | "))
                (setq item-name "item"))
            (if (equal item-name "value")
                (nl-llm-schema--add-primitive rules "value")
              (let ((bounded (or (nl-llm-schema--get item "minimum")
                                 (nl-llm-schema--get item "maximum"))))
                (when bounded (setq item-name "item"))
                (nl-llm-schema--visit item item-name rules))))
          (nl-llm-schema--add-rule
           rules name
           (if (equal item-name "value")
               "\"[\" space ( value (\",\" space value)* )? space \"]\""
             (concat "\"[\" space "
                     (nl-llm-schema--repetition
                      item-name minimum maximum "\",\" space")
                     " space \"]\"")))))))
     ((and (equal type "object")
           (eq (nl-llm-schema--get schema "additionalProperties") :false)
           (null (nl-llm-schema--get schema "properties")))
      (nl-llm-schema--add-rule rules name "\"{\" space \"}\""))
     ((and (equal type "object") (null (nl-llm-schema--get schema "properties")))
      (let ((additional (nl-llm-schema--get schema "additionalProperties")))
        (if (and (listp additional) (consp (car-safe additional)))
            (progn
              (nl-llm-schema--visit additional "additional-value" rules)
              (nl-llm-schema--add-primitive rules "string")
              (nl-llm-schema--add-rule
               rules "additional-kv" "string \":\" space additional-value")
              (nl-llm-schema--add-rule
               rules name
               "\"{\" space  (additional-kv ( \",\" space additional-kv )* )? space \"}\""))
          (nl-llm-schema--add-primitive rules "object")
          (nl-llm-schema--add-rule rules name "object"))))
     ((or (equal type "object") (nl-llm-schema--get schema "properties"))
      (let* ((properties (nl-llm-schema--get schema "properties"))
             (required (nl-llm-schema--get schema "required"))
             (required (mapcar (lambda (key)
                                 (if (symbolp key) (symbol-name key) key)) required))
             (additional-present (and (listp schema)
                                      (assoc-string "additionalProperties" schema)))
             (additional (nl-llm-schema--get schema "additionalProperties"))
             (additional-p (and additional-present (not (eq additional :false))))
             (optional-one (and (null required) (= (length properties) 1)
                                (not additional-p)))
             (optional-many (> (+ (length properties) (if additional-p 1 0))
                               (length required)))
             (names nil) (required-rules nil))
        (dolist (property properties)
          (let* ((key (if (symbolp (car property))
                          (symbol-name (car property)) (car property)))
                 (property-schema (cdr property))
                 (property-type (or (nl-llm-schema--get property-schema "type")
                                    (and (or (nl-llm-schema--get property-schema "anyOf")
                                             (nl-llm-schema--get property-schema "$ref"))
                                         key)))
                 (qualified (nl-llm-schema--qualified-name name key))
                 (property-rule (cond
                                 ((equal key "") "root")
                                 ((equal property-type "object")
                                  (if (member qualified
                                              '("root" "string" "integer" "number"
                                                "boolean" "null"))
                                      (concat qualified "-") qualified))
                                 ((or
                                      (and (listp property-schema)
                                           (assoc-string "const" property-schema))
                                      (nl-llm-schema--get property-schema "enum")) key)
                                 (t property-type)))
                 (key-rule (concat qualified "-kv")))
            (unless (and (or (member key required) optional-one optional-many) property-type
                         (or (member property-type
                                     '("string" "boolean" "number" "integer" "null" "object"))
                             (equal property-type key)))
              (error "Unsupported object property schema"))
            (nl-llm-schema--visit property-schema property-rule rules)
            (nl-llm-schema--add-rule
             rules key-rule
             (concat (nl-llm-schema--literal key) " space \":\" space " property-rule))
            (if (member key required)
                (push key-rule required-rules)
              (push key-rule names))))
        (setq names (nreverse names)
              required-rules (nreverse required-rules))
        (when additional-p
          (let ((value-rule
                 (if (and (listp additional) (consp (car-safe additional)))
                     (let ((additional-type
                            (nl-llm-schema--get additional "type")))
                       (if (member additional-type
                                   '("string" "boolean" "number" "integer" "null"))
                           (progn
                             (nl-llm-schema--visit additional additional-type rules)
                             additional-type)
                         (nl-llm-schema--visit additional "additional-value" rules)
                         "additional-value"))
                   (nl-llm-schema--add-primitive rules "value"))))
            (if (or names required-rules)
                (nl-llm-schema--add-rule
                 rules "additional-k"
                 (nl-llm-schema--not-strings
                  (mapcar (lambda (rule)
                            (substring rule 0 (string-match "-kv\\'" rule)))
                          (append required-rules names)) rules))
              (nl-llm-schema--add-primitive rules "string"))
            (nl-llm-schema--add-rule
             rules "additional-kv"
             (concat (if (or names required-rules) "additional-k" "string")
                     " \":\" space " value-rule))
            (setq names (append names '("additional-kv")))))
        (unless (or (= (+ (length names) (length required-rules))
                       (length properties))
                    optional-one optional-many)
          (error "Optional object properties are unsupported"))
        (nl-llm-schema--add-rule
         rules name
         (cond
          (optional-one
           (concat "\"{\" space  (" (car names) " )? space \"}\""))
          (optional-many
           (let ((suffixes nil))
             (cl-labels
                 ((add-rest (tail)
                    (when (cdr tail)
                      (let* ((current (car tail))
                             (next (cadr tail))
                             (rest (concat (replace-regexp-in-string "-kv\\'" "" current)
                                           "-rest"))
                             (next-rest (add-rest (cdr tail))))
                        (nl-llm-schema--add-rule
                         rules rest
                         (concat (if (equal next "additional-kv")
                                     (concat "( \",\" space " next " )*")
                                   (concat "( \",\" space " next " )?"))
                                 (if next-rest (concat " " next-rest) "")))
                        rest))))
               (let ((tail names))
                 (while tail
                   (push (if (equal (car tail) "additional-kv")
                             "additional-kv ( \",\" space additional-kv )*"
                           (concat (car tail)
                                   (if (cdr tail)
                                       (concat " " (add-rest tail)) ""))) suffixes)
                   (setq tail (cdr tail)))))
             (concat "\"{\" space "
                     (if required-rules
                         (concat (mapconcat #'identity required-rules " \",\" space ")
                                 " ( \",\" space ( ")
                       " (")
                     (mapconcat #'identity (nreverse suffixes) " | ")
                     (if required-rules " ) )? space \"}\""
                       " )? space \"}\""))))
          (t
           (concat "\"{\" space "
                   (mapconcat #'identity (append required-rules names) " \",\" space ")
                   " space \"}\""))))))
     ((equal type "string")
      (let ((pattern (nl-llm-schema--get schema "pattern"))
            (minimum (or (nl-llm-schema--get schema "minLength") 0))
            (maximum (nl-llm-schema--get schema "maxLength")))
        (if pattern
            (condition-case nil
                (let ((parsed (nl-llm-regex-to-rule pattern name)))
                  (dolist (rule (cdr parsed))
                    (nl-llm-schema--add-rule rules (car rule) (cdr rule)))
                  (nl-llm-schema--add-rule rules name (car parsed)))
              (error (nl-llm-schema--add-primitive rules "string")
                     (nl-llm-schema--add-rule rules name "string")))
          (if (or (> minimum 0) maximum)
            (let ((char-rule (nl-llm-schema--add-primitive rules "char")))
              (nl-llm-schema--add-rule
               rules name
               (let ((quote (char-to-string ?\"))
                     (slash (char-to-string ?\\)))
                 (concat quote slash quote quote " "
                         (nl-llm-schema--repetition char-rule minimum maximum)
                         " " quote slash quote quote))))
          (nl-llm-schema--add-primitive
           rules "string" (if (equal name "root") "root" "string"))))))
     (t
      (nl-llm-schema--add-primitive rules "value")
      (nl-llm-schema--add-rule rules name "value")))))

(defun nl-llm-schema-to-grammar (schema)
  "Convert supported JSON SCHEMA object or JSON string to GBNF."
  (when (stringp schema)
    (setq schema
          (json-parse-string schema :object-type 'alist :array-type 'list
                             :null-object nil :false-object :false)))
  (unless (and (listp schema) (consp (car-safe schema)))
    (error "JSON schema must be an object"))
  (let ((rules (make-hash-table :test 'equal))
        (nl-llm-schema--root schema))
    (puthash "space" nl-llm-schema--space-rule rules)
    (nl-llm-schema--visit schema "root" rules)
    (nl-llm-schema--format-rules rules)))

(provide 'nl-llm-schema)
;;; nl-llm-schema.el ends here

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

(defun nl-llm-schema--has-key-p (schema key)
  "Return non-nil when object SCHEMA contains KEY, including null values."
  (or (and (hash-table-p schema)
           (not (eq (gethash key schema :nl-llm-missing) :nl-llm-missing)))
      (and (listp schema) (assoc-string key schema))))

(defun nl-llm-schema--sequence-list (value)
  "Return a JSON array VALUE as a list."
  (if (and (vectorp value) (not (stringp value)))
      (append value nil) value))

(defun nl-llm-schema--resolve-ref (reference)
  "Resolve local REFERENCE against `nl-llm-schema--root'."
  (unless (and (stringp reference) (string-prefix-p "#/" reference))
    (error "Only local JSON Schema references are supported"))
  (let ((target nl-llm-schema--root)
        (parts (split-string (substring reference 2) "/"))
        found)
    (dolist (part parts)
      (setq part (replace-regexp-in-string "~1" "/"
                                           (replace-regexp-in-string "~0" "~" part t t)
                                           t t)
            found nil)
      (setq target
            (cond
             ((and (listp target) (assoc-string part target))
              (setq found t)
              (cdr (assoc-string part target)))
             ((and (vectorp target) (string-match-p "\\`[0-9]+\\'" part))
              (let ((index (string-to-number part)))
                (when (< index (length target))
                  (setq found t)
                  (aref target index))))
             (t nil))))
    (unless found (error "Unresolved JSON Schema reference: %s" reference))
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
    ("uuid" . ("\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\""))
    ("null" . ("\"null\""))
    ("array" . ("\"[\" space ( value (\",\" space value)* )? space \"]\"" "value"))
    ("object" . ("\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"" "string" "value"))
    ("value" . ("object | array | string | number | boolean | null" "object" "array" "string" "number" "boolean" "null"))
    ("char" . ("[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})"))
    ("string" . ("\"\\\"\" char* \"\\\"\"" "char")))
  "Primitive productions used by the JSON Schema converter.")

(defconst nl-llm-schema--string-format-rules
  '(("date" . ("[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )"))
    ("time" . ("([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )"))
    ("date-time" . ("date \"T\" time" "date" "time"))
    ("date-string" . ("\"\\\"\" date \"\\\"\"" "date"))
    ("time-string" . ("\"\\\"\" time \"\\\"\"" "time"))
    ("date-time-string" . ("\"\\\"\" date-time \"\\\"\"" "date-time")))
  "Date and time productions supported by llama.cpp b13726.")

(defun nl-llm-schema--add-rule (rules name value)
  "Add NAME with VALUE to RULES and return the final safe name."
  (let ((safe (replace-regexp-in-string "[^A-Za-z0-9-]+" "-"
                                        (if (equal name "") "root" name)))
        (suffix 0))
    (while (and (gethash safe rules) (not (equal (gethash safe rules) value)))
      (setq safe (concat (replace-regexp-in-string "[0-9]+\\'" "" safe)
                         (number-to-string suffix))
            suffix (1+ suffix)))
    (puthash safe value rules)
    safe))

(defun nl-llm-schema--add-primitive (rules name &optional rule-name)
  "Add primitive NAME under RULE-NAME and add dependencies to RULES."
  (let ((definition (or (assoc-string name nl-llm-schema--primitive-rules)
                        (assoc-string name nl-llm-schema--string-format-rules)))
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

(defun nl-llm-schema--object-optional-rest (keys first-optional kv-rules context rules)
  "Return the b13726 optional suffix for KEYS."
  (if (null keys)
      ""
    (let* ((key (car keys))
           (kv-name (cdr (assoc key kv-rules)))
           (comma-ref (concat "( \",\" space " kv-name " )"))
           (body (if first-optional
                     (concat comma-ref (if (equal key "*") "*" "?"))
                   (concat kv-name
                           (if (equal key "*")
                               (concat " " comma-ref "*") ""))))
           (tail (cdr keys)))
      (when tail
        (setq body
              (concat body " "
                      (nl-llm-schema--add-rule
                       rules (concat context key "-rest")
                       (nl-llm-schema--object-optional-rest
                        tail t kv-rules context rules)))))
      body)))

(defun nl-llm-schema--build-object-rule (properties required name additional rules)
  "Build an object production from PROPERTIES, REQUIRED and ADDITIONAL."
  (let* ((context (if (member name '("" "root")) "" (concat name "-")))
         (properties (copy-sequence properties))
         (required-props nil) (optional-props nil) (kv-rules nil) (prop-names nil))
    (dolist (property properties)
      (let* ((key (if (symbolp (car property)) (symbol-name (car property))
                    (car property)))
             (prop-name (concat context key))
             (prop-rule (nl-llm-schema--visit (cdr property) prop-name rules))
             (kv-name (nl-llm-schema--add-rule
                       rules (concat prop-name "-kv")
                       (concat (nl-llm-schema--literal key)
                               " space \":\" space " prop-rule))))
        (push (cons key kv-name) kv-rules)
        (push key prop-names)
        (if (member key required)
            (push key required-props)
          (push key optional-props))))
    (setq kv-rules (nreverse kv-rules)
          prop-names (nreverse prop-names)
          required-props (nreverse required-props)
          optional-props (nreverse optional-props))
    (when additional
      (let* ((value-rule (if (eq additional t)
                             (nl-llm-schema--add-primitive rules "value")
                           (nl-llm-schema--visit
                            additional (concat context "additional-value") rules)))
             (key-rule (if prop-names
                           (nl-llm-schema--add-rule
                            rules (concat context "additional-k")
                            (nl-llm-schema--not-strings prop-names rules))
                         (nl-llm-schema--add-primitive rules "string")))
             (kv-name (nl-llm-schema--add-rule
                       rules (concat context "additional-kv")
                       (concat key-rule " \":\" space " value-rule))))
        (push (cons "*" kv-name) kv-rules)
        (setq optional-props (append optional-props '("*")))))
    (if (and (null required-props) (null optional-props))
        "\"{\" space \"}\""
      (let ((rule (concat "\"{\" space "
                          (mapconcat (lambda (key) (cdr (assoc key kv-rules)))
                                     required-props " \",\" space "))))
        (when optional-props
          (let ((suffixes
                 (mapcar (lambda (key)
                           (nl-llm-schema--object-optional-rest
                            (memq key optional-props) nil kv-rules context rules))
                         optional-props)))
            (setq rule
                  (concat rule " ("
                          (if required-props " \",\" space ( " "")
                          (mapconcat #'identity suffixes " | ")
                          (if required-props " ) )? space \"}\""
                            " )? space \"}\"")))))
        (unless optional-props (setq rule (concat rule " space \"}\"")))
        rule))))

(defun nl-llm-schema--visit (schema name rules)
  "Convert supported SCHEMA to a production in RULES under NAME."
  (let* ((raw-name name)
         (name (if (equal name "") "root"
                 (if (member name '("boolean" "decimal-part" "integral-part"
                                    "integer" "number" "null" "array" "object"
                                    "value" "char" "string" "date" "time"
                                    "date-time" "date-string" "time-string"
                                    "date-time-string"))
                     (concat name "-") name)))
         (type (nl-llm-schema--get schema "type")))
    (cond
     ((and (listp schema) (assoc-string "const" schema))
      (nl-llm-schema--add-rule rules name
                               (nl-llm-schema--literal
                                (nl-llm-schema--get schema "const"))))
     ((nl-llm-schema--get schema "$ref")
      (let* ((reference (nl-llm-schema--get schema "$ref"))
             (ref-name (concat "ref"
                               (replace-regexp-in-string "[^A-Za-z0-9-]+" "-"
                                                         (substring reference 1))))
             (target (nl-llm-schema--resolve-ref reference)))
        (let ((target-name
               (if (gethash ref-name rules) ref-name
                 (nl-llm-schema--visit target ref-name rules))))
          (nl-llm-schema--add-rule rules name target-name))))
     ((nl-llm-schema--get schema "enum")
      (let ((values (nl-llm-schema--sequence-list
                     (nl-llm-schema--get schema "enum"))))
        (nl-llm-schema--add-rule
         rules name (concat "(" (mapconcat #'nl-llm-schema--literal values " | ") ")"))))
     ((or (nl-llm-schema--get schema "oneOf")
          (nl-llm-schema--get schema "anyOf"))
      (let ((alternatives (nl-llm-schema--sequence-list
                          (or (nl-llm-schema--get schema "oneOf")
                              (nl-llm-schema--get schema "anyOf"))))
            (names nil) (index 0))
        (dolist (alternative alternatives)
          (let ((alt-name (if (equal raw-name "")
                              (format "alternative-%d" index)
                            (format "%s-%d" raw-name index))))
            (push (nl-llm-schema--visit alternative alt-name rules) names)
            (setq index (1+ index))))
        (nl-llm-schema--add-rule rules name
                                 (mapconcat #'identity (nreverse names) " | "))))
     ((nl-llm-schema--get schema "allOf")
      (let* ((components (nl-llm-schema--sequence-list
                          (nl-llm-schema--get schema "allOf")))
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
          (nl-llm-schema--visit (car resolved) raw-name rules))
         ((or (cl-some (lambda (component)
                         (nl-llm-schema--get component "properties")) resolved)
              (cl-some (lambda (component)
                         (nl-llm-schema--get component "anyOf")) components))
          (let ((properties nil) (required nil))
            (dolist (component components)
              (let ((alternatives (nl-llm-schema--sequence-list
                                   (nl-llm-schema--get component "anyOf"))))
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
     ((and (vectorp type) (not (stringp type)) (> (length type) 0))
      (let ((names nil) (index 0))
        (dolist (alternative (append type nil))
          (let* ((alt-name (if (equal raw-name "")
                              (format "alternative-%d" index)
                            (format "%s-alternative-%d" raw-name index)))
                 (alt-schema (cons (cons "type" alternative)
                                   (cl-remove-if
                                    (lambda (entry) (equal (car entry) "type"))
                                    schema))))
            (push (if (equal alternative "null")
                      (nl-llm-schema--add-primitive rules "null")
                    (nl-llm-schema--visit alt-schema alt-name rules))
                  names)
            (setq index (1+ index))))
        (nl-llm-schema--add-rule rules name
                                 (mapconcat #'identity (nreverse names) " | "))))
     ((equal type "integer")
      (let* ((minimum
              (cond ((nl-llm-schema--has-key-p schema "minimum")
                     (ceiling (nl-llm-schema--get schema "minimum")))
                    ((nl-llm-schema--has-key-p schema "exclusiveMinimum")
                     (1+ (floor (nl-llm-schema--get schema "exclusiveMinimum"))))))
             (maximum
              (cond ((nl-llm-schema--has-key-p schema "maximum")
                     (floor (nl-llm-schema--get schema "maximum")))
                    ((nl-llm-schema--has-key-p schema "exclusiveMaximum")
                     (1- (ceiling (nl-llm-schema--get schema "exclusiveMaximum")))))))
        (when (and (null minimum) (null maximum))
          (setq minimum nil maximum nil))
        (if (and (null minimum) (null maximum))
            (nl-llm-schema--add-primitive
             rules "integer" (if (member name '("" "root")) "root" "integer"))
          (nl-llm-schema--add-rule
           rules name (concat "(" (nl-llm-schema--integer-range minimum maximum) ")")))))
     ((member type '("boolean" "null" "number"))
      (nl-llm-schema--add-primitive
       rules type (if (equal name "root") "root" type)))
     ((or (equal type "array")
          (and (null type)
               (or (nl-llm-schema--get schema "items")
                   (nl-llm-schema--get schema "prefixItems"))))
      (let* ((items-present (nl-llm-schema--has-key-p schema "items"))
             (items (nl-llm-schema--get schema "items"))
             (prefix (nl-llm-schema--get schema "prefixItems"))
             (tuple (cond ((and items-present (vectorp items) (not (stringp items)))
                           (append items nil))
                          ((and (not items-present) (vectorp prefix)
                                (not (stringp prefix)))
                           (append prefix nil))))
             (item (if items-present items prefix))
             (minimum (or (nl-llm-schema--get schema "minItems") 0))
             (maximum (nl-llm-schema--get schema "maxItems"))
             (context (if (equal name "root") "" (concat name "-"))))
        (if tuple
            (let ((parts nil) (index 0))
              (dolist (tuple-item tuple)
                (let ((tuple-rule
                       (nl-llm-schema--visit
                        tuple-item (concat context "tuple-" (number-to-string index))
                        rules)))
                  (push (if (= index 0) tuple-rule
                          (concat "\",\" space " tuple-rule)) parts)
                  (setq index (1+ index))))
              (nl-llm-schema--add-rule
               rules name
               (concat "\"[\" space " (mapconcat #'identity (nreverse parts) " ")
                       " space \"]\"")))
          (let* ((any-p (or (null item) (eq item t)
                            (and (listp item) (null item))))
                 (item-rule
                  (if any-p "value"
                    (nl-llm-schema--visit item (concat context "item") rules))))
            (if (and any-p (= minimum 0) (null maximum))
                (if (equal name "root")
                    (nl-llm-schema--add-primitive rules "array" "root")
                  (nl-llm-schema--add-primitive rules "array"))
              (when (equal item-rule "value")
                (nl-llm-schema--add-primitive rules "value")
                (setq item-rule (nl-llm-schema--add-rule
                                 rules (concat context "item") "value")))
              (nl-llm-schema--add-rule
               rules name
               (concat "\"[\" space "
                       (nl-llm-schema--repetition
                        item-rule minimum maximum "\",\" space")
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
             (required (nl-llm-schema--sequence-list
                        (nl-llm-schema--get schema "required")))
             (additional-present (nl-llm-schema--has-key-p
                                  schema "additionalProperties"))
             (additional (nl-llm-schema--get schema "additionalProperties")))
        (nl-llm-schema--add-rule
         rules name
             (nl-llm-schema--build-object-rule
          (or properties nil) required raw-name
          (and additional-present (not (eq additional :false))
               (if (null additional) t additional))
          rules))))
     ((equal type "string")
      (let ((pattern (nl-llm-schema--get schema "pattern"))
            (format-name (nl-llm-schema--get schema "format"))
            (minimum (or (nl-llm-schema--get schema "minLength") 0))
            (maximum (nl-llm-schema--get schema "maxLength")))
        (if pattern
            (condition-case nil
                (let ((parsed
                       (nl-llm-regex-to-rule
                        pattern
                        (replace-regexp-in-string "[^A-Za-z0-9-]+" "-" name))))
                  (dolist (rule (cdr parsed))
                    (nl-llm-schema--add-rule rules (car rule) (cdr rule)))
                  (nl-llm-schema--add-rule rules name (car parsed)))
              (error (nl-llm-schema--add-primitive rules "string")
                     (nl-llm-schema--add-rule rules name "string")))
          (if (equal format-name "uuid")
              (nl-llm-schema--add-primitive
               rules "uuid" (if (equal name "root") "root" "uuid"))
            (if (member format-name '("date" "time" "date-time"))
                (let ((prim-name (concat format-name "-string")))
                  (nl-llm-schema--add-primitive rules prim-name)
                  (nl-llm-schema--add-rule rules name prim-name))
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
           rules "string" (if (equal name "root") "root" "string"))))))))
     (t
      (nl-llm-schema--add-primitive rules "value")
      (nl-llm-schema--add-rule rules name "value")))))

(defun nl-llm-schema-to-grammar (schema)
  "Convert supported JSON SCHEMA object or JSON string to GBNF."
  (when (stringp schema)
    (setq schema
          (json-parse-string schema :object-type 'alist :array-type 'array
                             :null-object nil :false-object :false)))
  (unless (or (null schema)
              (and (listp schema) (consp (car-safe schema))))
    (error "JSON schema must be an object"))
  (let ((rules (make-hash-table :test 'equal))
        (nl-llm-schema--root schema))
    (puthash "space" nl-llm-schema--space-rule rules)
    (nl-llm-schema--visit schema "" rules)
    (nl-llm-schema--format-rules rules)))

(provide 'nl-llm-schema)
;;; nl-llm-schema.el ends here

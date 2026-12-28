;;; nl-llm-schema.el --- JSON Schema to GBNF -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'json)
(require 'cl-lib)

(defun nl-llm-schema--get (schema key)
  "Return KEY from alist or hash table SCHEMA."
  (cond
   ((hash-table-p schema) (gethash key schema))
   ((and (listp schema) (consp (car-safe schema)))
    (cdr (assoc-string key schema)))
   (t nil)))

(defun nl-llm-schema--digit-range (from to)
  "Format inclusive digit range FROM through TO."
  (if (= from to) (format "[%c]" from) (format "[%c-%c]" from to)))

(defun nl-llm-schema--more-digits (minimum maximum)
  "Format a b13726 digit sequence with MINIMUM and MAXIMUM digits."
  (concat "[0-9]"
          (unless (and (= minimum 1) (= maximum 1))
            (format "{%d%s%s}" minimum
                    (if (= minimum maximum) "" ",")
                    (if (= minimum maximum) ""
                      (if (= maximum 16) "" (number-to-string maximum)))))))

(cl-defun nl-llm-schema--integer-unbounded-min (minimum &optional decimals (top-level t))
  "Return b13726 GBNF for an integer at least MINIMUM."
  (let* ((decimals (or decimals 16))
         (less (max (1- decimals) 1)))
    (cond
     ((= minimum 0)
      (if top-level
          (concat "[0] | [1-9] " (nl-llm-schema--more-digits 0 less))
        (nl-llm-schema--more-digits 1 decimals)))
     ((<= minimum 9)
      (let* ((digit (+ ?0 minimum)) (start (if top-level ?1 ?0)))
        (concat
         (if (> digit start)
             (concat (nl-llm-schema--digit-range start (1- digit)) " "
                     (nl-llm-schema--more-digits 1 less) " | ") "")
         (nl-llm-schema--digit-range digit ?9) " "
         (nl-llm-schema--more-digits 0 less))))
     (t
      (let* ((digits (number-to-string minimum))
             (length (length digits))
             (first (aref digits 0))
             (rest (string-to-number (substring digits 1))))
        (concat
         (if (> first ?1)
             (concat (nl-llm-schema--digit-range
                      (if top-level ?1 ?0) (1- first)) " "
                     (nl-llm-schema--more-digits length less) " | ") "")
         (nl-llm-schema--digit-range first first) " ("
         (nl-llm-schema--integer-unbounded-min rest less nil) ")"
         (if (< first ?9)
             (concat " | " (nl-llm-schema--digit-range (1+ first) ?9) " "
                     (nl-llm-schema--more-digits (1- length) less)) "")))))))

(defun nl-llm-schema-to-grammar (schema)
  "Convert the supported JSON SCHEMA object or JSON string to GBNF.

The initial converter covers b13726's unbounded integer minimum cases."
  (when (stringp schema)
    (setq schema
          (json-parse-string schema :object-type 'alist :array-type 'list
                             :null-object nil :false-object :false)))
  (unless (and (listp schema) (equal (nl-llm-schema--get schema "type") "integer"))
    (error "Unsupported JSON schema in initial converter"))
  (let ((minimum (or (nl-llm-schema--get schema "minimum") 0)))
    (unless (integerp minimum) (error "Integer minimum must be an integer"))
    (format "root ::= (%s)\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"
            (nl-llm-schema--integer-unbounded-min minimum))))

(provide 'nl-llm-schema)
;;; nl-llm-schema.el ends here

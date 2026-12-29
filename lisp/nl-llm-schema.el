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

(defun nl-llm-schema-to-grammar (schema)
  "Convert an integer JSON SCHEMA object or JSON string to GBNF."
  (when (stringp schema)
    (setq schema
          (json-parse-string schema :object-type 'alist :array-type 'list
                             :null-object nil :false-object :false)))
  (let ((type (nl-llm-schema--get schema "type"))
        (minimum (nl-llm-schema--get schema "minimum"))
        (maximum (nl-llm-schema--get schema "maximum")))
    (unless (equal type "integer")
      (error "Unsupported JSON schema type: %S" type))
    (when (and minimum (not (integerp minimum)))
      (error "Integer minimum must be an integer"))
    (when (and maximum (not (integerp maximum)))
      (error "Integer maximum must be an integer"))
    (when (and minimum maximum (> minimum maximum))
      (error "Integer range is empty"))
    (if (and (null minimum) (null maximum))
        (concat "integral-part ::= [0] | [1-9] [0-9]{0,15}\n"
                "root ::= (\"-\"? integral-part)\n"
                "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n")
      (format "root ::= (%s)\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"
              (nl-llm-schema--integer-range minimum maximum)))))

(provide 'nl-llm-schema)
;;; nl-llm-schema.el ends here

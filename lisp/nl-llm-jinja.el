;;; nl-llm-jinja.el --- Jinja templates for NeLisp LLM -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Commentary:

;; A compact Jinja compiler and renderer used by the chat layer.

;;; Code:

(require 'cl-lib)

(defconst nl-llm-jinja--missing (make-symbol "nl-llm-jinja-missing"))

(defun nl-llm-jinja-compile (template)
  "Compile TEMPLATE to a reusable vector of literal and expression nodes."
  (unless (stringp template)
    (error "Jinja template must be a string"))
  (let* ((template (replace-regexp-in-string "\r\n?" "\n" template t t))
         (template (if (string-suffix-p "\n" template)
                       (substring template 0 -1)
                     template))
         (start 0)
        (nodes nil)
        (length (length template)))
    (while (< start length)
      (let ((open (string-match "{{" template start)))
        (if (null open)
            (progn
              (push (cons 'text (substring template start)) nodes)
              (setq start length))
          (when (> open start)
            (push (cons 'text (substring template start open)) nodes))
          (let ((close (string-match "}}" template (+ open 2))))
            (unless close
              (error "Jinja expression at byte %d is not closed" open))
            (let ((expression
                   (string-trim (substring template (+ open 2) close))))
              (unless (string-match-p "\\`[[:alpha:]_][[:alnum:]_]*\\'"
                                      expression)
                (error "Unsupported Jinja expression: %s" expression))
              (push (cons 'var expression) nodes))
            (setq start (+ close 2))))))
    (when (= start 0)
      (push (cons 'text "") nodes))
    (vconcat (nreverse nodes))))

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
               (or (null compiled) (consp (aref compiled 0))))
    (error "Invalid compiled Jinja template"))
  (mapconcat
   (lambda (node)
     (pcase (car node)
       ('text (cdr node))
       ('var (nl-llm-jinja--string (nl-llm-jinja--lookup (cdr node) vars)))
       (_ (error "Invalid compiled Jinja node"))))
   compiled ""))

(provide 'nl-llm-jinja)

;;; nl-llm-jinja.el ends here

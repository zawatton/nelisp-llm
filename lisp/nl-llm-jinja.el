;;; nl-llm-jinja.el --- Jinja templates for NeLisp LLM -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Commentary:

;; A compact Jinja compiler and renderer used by the chat layer.

;;; Code:

(require 'cl-lib)

(defun nl-llm-jinja-compile (template)
  "Compile TEMPLATE to a reusable vector of literal and expression nodes."
  (unless (stringp template)
    (error "Jinja template must be a string"))
  (let ((start 0)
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
            (push (cons 'expr
                        (string-trim (substring template (+ open 2) close)))
                  nodes)
            (setq start (+ close 2))))))
    (when (= start 0)
      (push (cons 'text "") nodes))
    (vconcat (nreverse nodes))))

(defun nl-llm-jinja--lookup (name vars)
  "Look up NAME in alist, plist, or hash table VARS."
  (cond
   ((hash-table-p vars) (gethash name vars))
   ((and (listp vars) (keywordp (car-safe vars)))
    (plist-get vars (intern (concat ":" name))))
   ((listp vars) (cdr (assoc-string name vars)))
   (t nil)))

(defun nl-llm-jinja--string (value)
  "Return Jinja's display string for VALUE in the supported scalar subset."
  (cond ((eq value t) "True")
        ((null value) "False")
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
       ('expr (nl-llm-jinja--string (nl-llm-jinja--lookup (cdr node) vars)))
       (_ (error "Invalid compiled Jinja node"))))
   compiled ""))

(provide 'nl-llm-jinja)

;;; nl-llm-jinja.el ends here

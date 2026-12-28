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
            (let* ((expression
                    (string-trim (substring template (+ open 2) close)))
                   (parts (split-string expression "[[:space:]]*|[[:space:]]*"))
                   (path (nl-llm-jinja--parse-path (car parts))))
              (if (cdr parts)
                  (push (list 'filters path (mapcar #'string-trim (cdr parts)))
                        nodes)
                (push (cons 'var path) nodes)))
            (setq start (+ close 2))))))
    (when (= start 0)
      (push (cons 'text "") nodes))
    (vconcat (nreverse nodes))))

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

(defun nl-llm-jinja--filter (value name)
  "Apply supported no-argument filter NAME to VALUE."
  (pcase name
    ((or "upper" "lower" "trim" "strip")
     (let ((string (nl-llm-jinja--string value)))
       (pcase name
         ("upper" (upcase string))
         ("lower" (downcase string))
         (_ (string-trim string)))))
    ((or "length" "count")
     (cond ((stringp value) (length value))
           ((or (vectorp value) (listp value)) (length value))
           ((hash-table-p value) (hash-table-count value))
           (t (error "Jinja length filter requires a sequence or mapping"))))
    (_ (error "Unknown Jinja filter: %s" name))))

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
       ('var (nl-llm-jinja--string (nl-llm-jinja--resolve-path (cdr node) vars)))
       ('filters
        (nl-llm-jinja--string
         (let ((value (nl-llm-jinja--resolve-path (nth 1 node) vars)))
           (dolist (filter (nth 2 node))
             (setq value (nl-llm-jinja--filter value filter)))
           value)))
       (_ (error "Invalid compiled Jinja node"))))
   compiled ""))

(provide 'nl-llm-jinja)

;;; nl-llm-jinja.el ends here

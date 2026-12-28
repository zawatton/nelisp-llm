;;; nl-llm-chat.el --- Chat template application -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Commentary:

;; Normalize OpenAI-style messages and render a caller-provided chat template.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-jinja)

(defun nl-llm-chat--key-name (key)
  "Return KEY as an unprefixed string."
  (cond ((keywordp key) (substring (symbol-name key) 1))
        ((symbolp key) (symbol-name key))
        ((stringp key) key)
        (t (error "Invalid chat field name: %S" key))))

(defun nl-llm-chat--fields (object)
  "Convert alist, plist, or hash table OBJECT to a string-keyed alist."
  (let ((fields nil))
    (cond
     ((hash-table-p object)
      (maphash (lambda (key value)
                 (push (cons (nl-llm-chat--key-name key) value) fields))
               object))
     ((and (listp object) (keywordp (car-safe object)))
      (while object
        (push (cons (nl-llm-chat--key-name (pop object)) (pop object)) fields)))
     ((listp object)
      (dolist (pair object)
        (when (consp pair)
          (push (cons (nl-llm-chat--key-name (car pair)) (cdr pair)) fields)))))
    (nreverse fields)))

(defun nl-llm-chat--message (message)
  "Normalize one OpenAI-style MESSAGE."
  (nl-llm-chat--fields message))

(defun nl-llm-chat-apply (messages plist)
  "Render MESSAGES using options in PLIST and return a string.
PLIST accepts :template, :tools, :add-generation-prompt, :kwargs, :bos,
and :eos. MESSAGES may contain plists or alists in OpenAI form."
  (let* ((template (plist-get plist :template))
         (kwargs (nl-llm-chat--fields (plist-get plist :kwargs)))
         (fixed `(("messages" . ,(mapcar #'nl-llm-chat--message messages))
                  ("tools" . ,(or (plist-get plist :tools) []))
                  ("add_generation_prompt" . ,(if (plist-get plist :add-generation-prompt)
                                                  t :false))
                  ("bos_token" . ,(or (plist-get plist :bos) "<s>"))
                  ("eos_token" . ,(or (plist-get plist :eos) "</s>"))))
         (vars (append kwargs
                       (cl-remove-if (lambda (entry)
                                       (assoc-string (car entry) kwargs))
                                     fixed))))
    (unless (stringp template)
      (error "Chat template must be a string"))
    (nl-llm-jinja-render (nl-llm-jinja-compile template) vars)))

(provide 'nl-llm-chat)

;;; nl-llm-chat.el ends here

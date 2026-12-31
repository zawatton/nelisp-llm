;;; nl-llm-chat.el --- Chat template application -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Commentary:

;; Normalize OpenAI-style messages and render a caller-provided chat template.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-jinja)

(defconst nl-llm-chat-template-names
  '("chatml" "llama2" "llama2-sys" "llama2-sys-bos" "llama2-sys-strip"
    "mistral-v1" "mistral-v3" "mistral-v3-tekken" "mistral-v7"
    "mistral-v7-tekken" "phi3" "phi4" "falcon3" "zephyr" "monarch"
    "gemma" "orion" "openchat" "vicuna" "vicuna-orca" "deepseek"
    "deepseek2" "deepseek3" "deepseek-ocr" "command-r" "llama3"
    "chatglm3" "chatglm4" "glmedge" "minicpm" "exaone3" "exaone4"
    "exaone-moe" "rwkv-world" "granite" "granite-4.0" "granite-4.1"
    "gigachat" "megrez" "yandex" "bailing" "bailing-think" "bailing2"
    "llama4" "smolvlm" "hunyuan-moe" "gpt-oss" "hunyuan-dense"
    "hunyuan-vl" "kimi-k2" "seed_oss" "grok-2" "pangu-embedded"
    "solar-open")
  "Built-in template names from llama.cpp b13726's llama-chat.cpp.")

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

(defun nl-llm-chat--set-default-field (fields name value)
  "Return FIELDS with default NAME=VALUE only when NAME is absent."
  (if (assoc name fields)
      fields
    (append fields (list (cons name value)))))

(defun nl-llm-chat-apply (messages plist)
  "Render MESSAGES using options in PLIST and return a string.
PLIST accepts :template, :tools, :add-generation-prompt, :kwargs, :bos,
and :eos. MESSAGES may contain plists or alists in OpenAI form."
  (let* ((template (plist-get plist :template))
         (kwargs (nl-llm-chat--fields (plist-get plist :kwargs)))
         (fixed `(("messages" . ,(vconcat
                                   (mapcar #'nl-llm-chat--message messages)))
                  ("add_generation_prompt" .
                   ,(if (plist-member plist :add-generation-prompt)
                        (if (plist-get plist :add-generation-prompt) t :false)
                      t))
                  ("bos_token" . ,(or (plist-get plist :bos) "<s>"))
                  ("eos_token" . ,(or (plist-get plist :eos) "</s>"))))
         (fixed (if (plist-member plist :tools)
                    (cons (cons "tools" (plist-get plist :tools)) fixed)
                  fixed))
         ;; llama.cpp applies extra context before the final generation-prompt
         ;; flag.  A true API flag therefore overrides a same-named kwarg.
         (generation-prompt (if (plist-member plist :add-generation-prompt)
                                (plist-get plist :add-generation-prompt)
                              t))
         (kwargs (if generation-prompt
                     (cl-remove-if (lambda (entry)
                                     (equal (car entry) "add_generation_prompt"))
                                   kwargs)
                   kwargs))
         (vars (append kwargs
                       (cl-remove-if (lambda (entry)
                                       (assoc-string (car entry) kwargs))
                                     fixed)))
         (preserve-reasoning (assoc "preserve_reasoning" vars))
         (reasoning-effort (assoc "reasoning_effort" vars)))
    ;; b13726 derives these values when a caller has not supplied the field.
    (when (and preserve-reasoning
               (memq (cdr preserve-reasoning) '(t :false)))
      (let ((enabled (cdr preserve-reasoning)))
        (setq vars (nl-llm-chat--set-default-field vars "preserve_thinking" enabled)
              vars (nl-llm-chat--set-default-field vars "clear_thinking"
                                                   (if enabled :false t))
              vars (nl-llm-chat--set-default-field
                    vars "truncate_history_thinking" (if enabled :false t))
              vars (nl-llm-chat--set-default-field vars "drop_thinking"
                                                   (if enabled :false t)))))
    (when (and reasoning-effort
               (stringp (cdr reasoning-effort))
               (not (string-empty-p (cdr reasoning-effort))))
      (setq vars (nl-llm-chat--set-default-field
                  vars "reasoning_strength" (cdr reasoning-effort))))
    (unless (stringp template)
      (error "Chat template must be a string"))
    (nl-llm-jinja-render (nl-llm-jinja-compile template) vars)))

(provide 'nl-llm-chat)

;;; nl-llm-chat.el ends here

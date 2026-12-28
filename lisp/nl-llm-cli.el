;;; nl-llm-cli.el --- terminal chat and completion front ends  -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'cl-lib)
(require 'subr-x)

(cl-defstruct (nl-llm-cli-session (:constructor nl-llm-cli--session-create))
  backend options messages last-generation)

(defun nl-llm-cli--call (backend key &rest arguments)
  "Call BACKEND function KEY with ARGUMENTS."
  (let ((function (plist-get backend key)))
    (unless (functionp function) (error "Backend lacks %s" key))
    (apply function arguments)))

(defun nl-llm-cli--read-file (path)
  "Read UTF-8 text from PATH."
  (with-temp-buffer
    (let ((coding-system-for-read 'utf-8-unix)) (insert-file-contents path))
    (buffer-string)))

(defun nl-llm-cli-session-new (backend &optional options)
  "Create a chat session over BACKEND with OPTIONS.

BACKEND is a plist with :render (messages to prompt), :tokenize, :generate
(prompt ids, parameters, token callback), and :detokenize functions."
  (let* ((opts (copy-sequence options))
         (system (or (plist-get opts :system-prompt) ""))
         (file (plist-get opts :prompt-file))
         messages)
    (when file
      (setq opts (plist-put opts :initial-prompt (nl-llm-cli--read-file file))))
    (unless (string-empty-p system)
      (push (list :role "system" :content system) messages))
    (nl-llm-cli--session-create :backend backend :options opts :messages messages)))

(defun nl-llm-cli--clip-reverse-prompt (text marker)
  "Return TEXT truncated before MARKER, when it occurs."
  (if (and (stringp marker) (not (string-empty-p marker))
           (string-match (regexp-quote marker) text))
      (substring text 0 (match-beginning 0))
    text))

(defun nl-llm-cli--display-text (session text)
  "Apply reasoning visibility and terminal color settings from SESSION."
  (let* ((options (nl-llm-cli-session-options session))
         (text (if (plist-get options :show-reasoning) text
                 (replace-regexp-in-string
                  "<think>\\(?:.\\|\n\\)*?</think>\n?" "" text))))
    (if (and (plist-get options :color)
             (if (plist-member options :isatty)
                 (plist-get options :isatty)
               (and (not noninteractive) (fboundp 'tty-type)
                    (tty-type) (not (equal (tty-type) "dumb")))))
        (concat "\e[32m" text "\e[0m")
      text)))

(defun nl-llm-cli-session-turn (session user-text &optional callback)
  "Generate one turn for USER-TEXT in SESSION and return display text.

CALLBACK, when non-nil, receives each generated token id."
  (let* ((backend (nl-llm-cli-session-backend session))
         (options (nl-llm-cli-session-options session))
         (messages (nl-llm-cli-session-messages session))
         (initial (plist-get options :initial-prompt))
         (user (if initial (concat initial user-text) user-text))
         (history (append (reverse (copy-sequence messages))
                          (list (list :role "user" :content user))))
         (prompt (nl-llm-cli--call backend :render history))
         (prompt-ids (nl-llm-cli--call backend :tokenize prompt))
         generated-reversed
         (on-token (lambda (token &rest _metadata)
                     (if (listp token)
                         (dolist (id token) (push id generated-reversed))
                       (push token generated-reversed))
                     (when callback (funcall callback token))))
         (generation (nl-llm-cli--call backend :generate prompt-ids options on-token))
         (ids (nreverse generated-reversed))
         (raw (nl-llm-cli--call backend :detokenize ids))
         (raw (nl-llm-cli--clip-reverse-prompt
               raw (plist-get options :reverse-prompt)))
         (shown (nl-llm-cli--display-text session raw)))
    (when initial
      (setf (nl-llm-cli-session-options session)
            (plist-put options :initial-prompt nil)))
    (setf (nl-llm-cli-session-messages session)
          (cons (list :role "assistant" :content raw)
                (cons (list :role "user" :content user) messages))
          (nl-llm-cli-session-last-generation session) generation)
    (let ((path (plist-get options :session-log)))
      (when path
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region (format "user:\n%s\nassistant:\n%s\n" user shown)
                        nil path t 'silent))))
    shown))

(defun nl-llm-cli-read-multiline (&optional reader)
  "Read input lines until `.'; return the joined text.
READER defaults to `read-string' and is injectable for tests."
  (let ((read-line (or reader (lambda (prompt) (read-string prompt)))) lines done)
    (while (not done)
      (let ((line (funcall read-line (if lines "... " ">> "))))
        (if (equal line ".") (setq done t) (push line lines))))
    (mapconcat #'identity (nreverse lines) "\n")))

(defun nl-llm-cli--command (session input writer)
  "Handle slash command INPUT and return non-nil when handled."
  (cond
   ((member input '("/quit" "/exit")) :quit)
   ((equal input "/clear")
    (setf (nl-llm-cli-session-messages session)
          (let ((system (cl-find "system" (nl-llm-cli-session-messages session)
                                 :key (lambda (m) (plist-get m :role))
                                 :test #'equal)))
            (and system (list system))))
    (funcall writer "Conversation cleared.") t)
   ((equal input "/help") (funcall writer "Commands: /help, /clear, /exit") t)
   (t nil)))

(defun nl-llm-cli-run (backend &optional options reader writer)
  "Run the chat loop over BACKEND, with injectable READER and WRITER.
OPTIONS configure system prompt, prompt file, single turn, reverse prompt,
multi-line input, reasoning visibility, color/terminal state, and session log."
  (let* ((session (nl-llm-cli-session-new backend options))
         (read-line (or reader (lambda (_prompt) (read-string ">> "))))
         (write-line (or writer (lambda (text) (princ (concat text "\n")))))
         (initial (plist-get (nl-llm-cli-session-options session) :initial-prompt))
         (done (and initial
                    (plist-get (nl-llm-cli-session-options session) :single-turn))))
    (when initial (funcall write-line (nl-llm-cli-session-turn session "")))
    (while (not done)
      (let* ((input (funcall read-line ">> "))
             (text (if (and input
                            (plist-get (nl-llm-cli-session-options session)
                                       :multiline-input))
                       (concat input "\n" (nl-llm-cli-read-multiline read-line))
                     input))
             (command (and text (nl-llm-cli--command session text write-line))))
        (cond ((eq command :quit) (setq done t))
              ((null text) (setq done t))
              ((not command)
               (funcall write-line (nl-llm-cli-session-turn session text))
               (when (plist-get (nl-llm-cli-session-options session) :single-turn)
                 (setq done t))))))
    session))

(defun nl-llm-cli-complete (backend prompt &optional parameters callback)
  "Run plain completion for PROMPT using BACKEND and return a result plist."
  (let* ((prompt-ids (nl-llm-cli--call backend :tokenize prompt))
         generated-reversed
         (on-token (lambda (token &rest _metadata)
                     (if (listp token)
                         (dolist (id token) (push id generated-reversed))
                       (push token generated-reversed))
                     (when callback (funcall callback token))))
         (generation (nl-llm-cli--call backend :generate prompt-ids
                                       parameters on-token))
         (ids (nreverse generated-reversed)))
    (list :text (nl-llm-cli--call backend :detokenize ids)
          :token-ids ids :generation generation)))

(provide 'nl-llm-cli)
;;; nl-llm-cli.el ends here

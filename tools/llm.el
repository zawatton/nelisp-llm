;;; llm.el --- NeLisp/Emacs language model command entry point -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(add-to-list 'load-path
             (expand-file-name "../lisp"
                               (file-name-directory (or load-file-name buffer-file-name))))

(require 'nl-llm-args)
(require 'nl-llm-cli)
(require 'json)

(defvar url-request-method)
(defvar url-request-extra-headers)
(defvar url-request-data)

(define-error 'nl-llm-openai-http-error "OpenAI-compatible HTTP error")

(defun nl-llm-openai--write-retry-line (line)
  "Write retry LINE to stderr on Emacs or the NeLisp message channel."
  (if (and (boundp 'external-debugging-output) external-debugging-output)
      (princ (concat line "\n") external-debugging-output)
    (message "%s" line)))

(defun nl-llm-openai--endpoint (base-url)
  "Return chat completions endpoint for BASE-URL."
  (let ((base (replace-regexp-in-string "/+$" "" base-url)))
    (cond ((string-suffix-p "/chat/completions" base) base)
          ((string-suffix-p "/v1" base) (concat base "/chat/completions"))
          ((string-suffix-p "/completions" base) base)
          (t (concat base "/v1/chat/completions")))))

(defun nl-llm-openai--opencode-url-p (url)
  "Return non-nil when URL's host contains the reference OpenCode marker."
  (and (string-match "^[A-Za-z]+://\\([^/:]+\\)" url)
       (string-match-p "opencode" (downcase (match-string 1 url)))))

(defun nl-llm-openai-new-session-id (task-id)
  "Return a fresh reference-style session id for TASK-ID."
  (let* ((hex (mapconcat (lambda (_index) (format "%04x" (random #x10000)))
                         (number-sequence 0 7) ""))
         (variant (aref "89ab" (random 4)))
         (uuid (concat (substring hex 0 12) "4" (substring hex 13 16)
                       (char-to-string variant) (substring hex 17))))
    (concat (format "%s" task-id) "-" uuid)))

(defun nl-llm-openai--post (url headers body timeout)
  "POST JSON BODY with HEADERS to URL, returning a decoded object."
  (require 'url)
  (let ((url-request-method "POST")
        (url-request-extra-headers headers)
        (url-request-data (encode-coding-string body 'utf-8 t))
        (buffer (url-retrieve-synchronously url t t timeout)))
    (unless buffer (error "OpenAI-compatible request timed out"))
    (unwind-protect
        (with-current-buffer buffer
          (goto-char (point-min))
          (unless (looking-at "HTTP/[0-9.]+ \\([0-9]+\\)")
            (error "Response has no HTTP status line"))
          (let ((status (string-to-number (match-string 1))))
            (unless (and (>= status 200) (< status 300))
              (re-search-forward "^\r?$" nil t)
              (signal 'nl-llm-openai-http-error
                      (list status (buffer-substring-no-properties (point) (point-max)))))
            (goto-char (point-min)))
          (unless (re-search-forward "^\r?$" nil t)
            (error "Response has no HTTP header separator"))
          (let ((json-object-type 'hash-table)
                (json-array-type 'vector)
                (json-key-type 'symbol))
            (json-read)))
      (kill-buffer buffer))))

(defun nl-llm-openai--valid-reply-p (response)
  "Return non-nil when RESPONSE has a usable chat completion reply."
  (null (nl-llm-openai--null-reply-reason response)))

(defun nl-llm-openai--null-reply-reason (response)
  "Return the b13726 `llama-eval.py' failure reason for RESPONSE, or nil."
  (if (not (or (hash-table-p response)
               (and (consp response)
                    (or (consp (car response)) (symbolp (car response))))))
      "reply is not a JSON object"
    (let* ((choices (nl-llm-openai--field response 'choices))
           (choice (if (vectorp choices)
                       (and (> (length choices) 0) (aref choices 0))
                     (car choices)))
           (message (nl-llm-openai--field choice 'message)))
      (cond ((null choices) "reply has no choices")
            ((null message) "reply has no message")
            ((not (or (nl-llm-openai--field message 'content)
                      (nl-llm-openai--field message 'tool_calls)
                      (nl-llm-openai--field message 'reasoning_content)))
             "reply is empty")))))

(defun nl-llm-openai--post-with-retry (post url headers body timeout retries delay
                                            retry-writer)
  "Call POST with reference retry behavior and return a usable response.
RETRIES is the number of resends. DELAY is the initial exponential delay."
  (let ((attempt 0) result reason stop)
    (while (and (<= attempt retries) (not result) (not stop))
      (when (> attempt 0)
        (funcall retry-writer
                 (format "  [%s] %s; retry %d/%d in %.0fs"
                         url reason attempt retries
                         (* delay (expt 2 (1- attempt)))))
        (when (> delay 0) (sleep-for (* delay (expt 2 (1- attempt))))))
      (condition-case err
          (let ((response (funcall post url headers body timeout)))
            (if (nl-llm-openai--valid-reply-p response)
                (setq result response)
              (setq reason (nl-llm-openai--null-reply-reason response))))
        (nl-llm-openai-http-error
         (let ((status (car (cdr err))))
           (setq reason (format "HTTP %d: %s" status (or (cadr (cdr err)) "")))
           (when (and (< status 500) (not (memq status '(408 409 425 429))))
             (setq stop t))))
        (error (setq reason (error-message-string err))))
      (unless result (setq attempt (1+ attempt))))
    (or result
        (user-error "%s (after %d attempt%s)" (or reason "request failed")
                    attempt (if (= attempt 1) "" "s")))))

(defun nl-llm-openai--field (object key)
  "Get KEY from alist or hash table OBJECT."
  (if (hash-table-p object) (gethash key object) (alist-get key object)))

(defun nl-llm-openai--benchmark-request (prompt session-id endpoint model headers
                                               options post timeout retries
                                               retry-delay retry-writer)
  "Run one benchmark request for PROMPT and return its result row."
  (let* ((request-headers
          (append headers
                  (and session-id (nl-llm-openai--opencode-url-p endpoint)
                       (list (cons "x-opencode-session" session-id)))))
         (fields `((model . ,model)
                   (messages . [((role . "user") (content . ,prompt))])
                   (n_predict . ,(or (plist-get options :n-predict)
                                     (plist-get options :max-tokens) -1))))
         (start (float-time)) response elapsed choices choice message text usage
         tokens timings)
    (dolist (mapping '((:temperature . temperature) (:top-k . top_k)
                       (:top-p . top_p) (:min-p . min_p)
                       (:reasoning-effort . reasoning_effort)))
      (when (plist-member options (car mapping))
        (setq fields (append fields
                             (list (cons (cdr mapping)
                                         (plist-get options (car mapping))))))))
    (setq response
          (nl-llm-openai--post-with-retry
           post endpoint request-headers (json-encode fields) timeout retries
           retry-delay retry-writer)
          elapsed (- (float-time) start)
          choices (nl-llm-openai--field response 'choices)
          choice (if (vectorp choices) (and (> (length choices) 0) (aref choices 0))
                   (car choices))
          message (nl-llm-openai--field choice 'message)
          text (or (nl-llm-openai--field message 'content)
                   (nl-llm-openai--field choice 'text)
                   (nl-llm-openai--field message 'reasoning_content))
          usage (nl-llm-openai--field response 'usage)
          tokens (or (nl-llm-openai--field usage 'completion_tokens) 0)
          timings (nl-llm-openai--field response 'timings))
    (list :prompt prompt :text text :latency-ms (* elapsed 1000.0)
          :completion-tokens tokens
          :tokens-per-second (if (> elapsed 0) (/ tokens elapsed) 0.0)
          :generation-tokens-per-second
          (nl-llm-openai--field timings 'predicted_per_second)
          :generation-ms (nl-llm-openai--field timings 'predicted_ms)
          :finish-reason (nl-llm-openai--field choice 'finish_reason))))

(defun nl-llm-openai-benchmark (base-url model prompts &optional api-key options request)
  "Benchmark PROMPTS against an OpenAI-compatible endpoint.

BASE-URL may be a server root, `/v1', or a complete completions endpoint.
MODEL is sent in each request. API-KEY defaults to `LLAMA_API_KEY'.
OPTIONS may set `:n-predict' (or the `:max-tokens' alias), `:temperature',
  `:top-k', `:top-p', `:min-p', `:reasoning-effort', `:threads',
  `:session-id', `:session-ids' (one per prompt), `:task-ids' (unique ids),
and `:timeout'. REQUEST is injectable and receives URL, HEADERS, and JSON BODY;
the default performs an HTTP POST."
  (let* ((api-key (or api-key (getenv "LLAMA_API_KEY")))
         (endpoint (nl-llm-openai--endpoint base-url))
         (timeout (or (plist-get options :timeout) 120))
         (retries (or (plist-get options :retries) 5))
         (retry-delay (or (plist-get options :retry-delay) 10.0))
         (retry-writer (or (plist-get options :retry-writer)
                           #'nl-llm-openai--write-retry-line))
         (post (or request #'nl-llm-openai--post))
         (thread-count (or (plist-get options :threads) 1))
         (headers (append '(("Content-Type" . "application/json"))
                          (and api-key
                               (list (cons "Authorization"
                                           (concat "Bearer " api-key))))))
         (count (length prompts))
         (session-ids (plist-get options :session-ids))
         (task-ids (plist-get options :task-ids))
         (sessions (make-vector count nil))
         (results (make-vector count nil))
         (workers (min count (max 1 (if (integerp thread-count)
                                        thread-count 1))))
         (parallel (and (> workers 1) (fboundp 'make-thread)
                        (fboundp 'thread-join))))
    (unless (and (integerp thread-count) (> thread-count 0))
      (user-error ":threads must be a positive integer"))
    (dotimes (index count)
      (aset sessions index
            (or (and (vectorp session-ids) (not (stringp session-ids))
                     (< index (length session-ids)) (aref session-ids index))
                (and (listp session-ids) (nth index session-ids))
                (and (nth index task-ids)
                     (nl-llm-openai-new-session-id (nth index task-ids)))
                (plist-get options :session-id))))
    (if parallel
        (let (threads)
          (dotimes (worker workers)
            (let ((worker-index worker) (worker-step workers))
              (push
               (make-thread
                (lambda ()
                  (let ((index worker-index))
                    (while (< index count)
                      (aset results index
                            (condition-case err
                                (nl-llm-openai--benchmark-request
                                 (nth index prompts) (aref sessions index) endpoint
                                 model headers options post timeout retries retry-delay
                                 retry-writer)
                              (error (cons :error err))))
                      (setq index (+ index worker-step))))))
               threads)))
          (dolist (thread threads) (thread-join thread)))
      (dotimes (index count)
        (aset results index
              (nl-llm-openai--benchmark-request
               (nth index prompts) (aref sessions index) endpoint model headers
               options post timeout retries retry-delay retry-writer))))
    (let ((total-time 0.0) (total-tokens 0) rows)
      (dotimes (index count)
        (let ((row (aref results index)))
          (when (and (consp row) (eq (car row) :error))
            (signal (cadr row) (cddr row)))
          (setq total-time (+ total-time (/ (plist-get row :latency-ms) 1000.0))
                total-tokens (+ total-tokens (plist-get row :completion-tokens)))
          (push row rows)))
      (setq rows (nreverse rows))
    (list :endpoint endpoint :model model :requests rows
          :mean-latency-ms (if rows (/ (* 1000.0 total-time) (length rows)) 0.0)
          :tokens-per-second (if (> total-time 0) (/ total-tokens total-time) 0.0)))))

(defun nl-llm-completion-main (backend arguments &optional writer)
  "Run the plain completion front end over BACKEND and ARGUMENTS.
WRITER receives reference help/version/script or the generated completion text.
The prompt may come from `--prompt', `--file', or positional text."
  (let (filtered conversation conversation-set)
    (dolist (argument (or arguments command-line-args-left))
      (cond ((member argument '("-cnv" "--conversation"))
             (setq conversation t conversation-set t))
            ((member argument '("-no-cnv" "--no-conversation"))
             (setq conversation nil conversation-set t))
            (t (push argument filtered))))
    (let* ((parsed (nl-llm-args-parse (nreverse filtered) "llama-completion"))
           (write-text (or writer #'princ))
           (positionals (plist-get parsed :positionals))
           (prompt (or (plist-get parsed :prompt)
                       (and positionals (mapconcat #'identity positionals " "))))
           (prompt (or prompt
                       (and (plist-get parsed :prompt_file)
                            (nl-llm-cli--read-prompt-file
                             (plist-get parsed :prompt_file)))))
           (prompt (if (and prompt
                            (or (not (plist-member parsed :escape))
                                (plist-get parsed :escape)))
                       (nl-llm-cli--process-escapes prompt)
                     prompt))
           (parameters (if conversation-set
                           (plist-put parsed :conversation-mode conversation)
                         parsed))
           (prompt (if (and backend prompt conversation-set conversation)
                       (nl-llm-cli--call
                        backend :render
                        (append
                         (and (plist-get parsed :system_prompt)
                              (list (list :role "system"
                                          :content (plist-get parsed :system_prompt))))
                         (list (list :role "user" :content prompt))))
                     prompt)))
      (cond
       ((or (plist-get parsed :help) (plist-get parsed :usage))
        (funcall write-text nl-llm-args--completion-help) :help)
       ((plist-get parsed :version)
        (funcall write-text nl-llm-args--completion-version) :version)
       ((plist-get parsed :completion)
        (funcall write-text nl-llm-args--completion-script) :completion-bash)
       ((null backend) (user-error "A model backend is required for completion"))
       ((null prompt) (user-error "A prompt is required for completion"))
       (t
        (let ((result (nl-llm-cli-complete backend prompt parameters)))
          (funcall write-text (plist-get result :text))
          result))))))

(defun nl-llm-cli-main (&optional backend arguments writer)
  "Dispatch ARGUMENTS through BACKEND and return the selected command result.

BACKEND is the engine plist used by `nl-llm-cli-run'. WRITER defaults to
`princ' and is injectable for tests. Without a prompt ARGUMENT, run the
interactive chat loop."
  (let* ((args (or arguments command-line-args-left))
         (parsed (nl-llm-args-parse args))
         (write-line (or writer #'princ)))
    (cond
     ((or (plist-get parsed :help) (plist-get parsed :usage))
      (funcall write-line (nl-llm-args-help))
      :help)
     ((plist-get parsed :version)
      (funcall write-line (nl-llm-args-version))
      :version)
     ((plist-get parsed :completion)
      (funcall write-line (nl-llm-args-bash-completion))
      :completion-bash)
     ((null backend) (user-error "A model backend is required for generation"))
     ((or (plist-get parsed :positionals) (plist-get parsed :prompt)
          (plist-get parsed :prompt_file))
      (let* ((positionals (plist-get parsed :positionals))
             (prompt (or (plist-get parsed :prompt)
                         (and positionals (mapconcat #'identity positionals " "))))
             (prompt (if (and prompt
                              (or (not (plist-member parsed :escape))
                                  (plist-get parsed :escape)))
                         (nl-llm-cli--process-escapes prompt)
                       prompt))
             (options (copy-sequence parsed))
            (used nil))
        (when (plist-get parsed :system_prompt)
          (setq options (plist-put options :system-prompt
                                   (plist-get parsed :system_prompt))))
        (when (plist-get parsed :antiprompt)
          (let ((markers (plist-get parsed :antiprompt)))
            (when (stringp markers) (setq markers (list markers)))
            (setq options
                  (plist-put
                   options :reverse-prompt
                   (if (and (or (not (plist-member parsed :escape))
                                (plist-get parsed :escape)))
                       (mapcar #'nl-llm-cli--process-escapes markers)
                     markers)))))
        (setq options (plist-put options :single-turn t))
        (when prompt (setq options (plist-put options :initial-prompt prompt)))
        (when (plist-get parsed :prompt_file)
          (setq options (plist-put options :prompt-file
                                  (plist-get parsed :prompt_file))))
        (nl-llm-cli-run backend options
                        (lambda (_prompt)
                          (unless used (setq used t) ""))
                        write-line)))
     (t (nl-llm-cli-run backend nil nil write-line)))))

(provide 'llm)
;;; llm.el ends here

;;; nl-llm-server.el --- llama.cpp compatible HTTP service -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
;; This module defines an injectable backend contract and a deterministic CPU
;; backend. Model execution is deliberately not coupled to the HTTP layer.

;;; Code:

(require 'cl-lib)
(require 'json)
(require 'nl-llm-http)

(defvar nl-llm-server-backend nil "Backend plist used by the current service.")
(defvar nl-llm-server-process nil "Listening network process.")
(defvar nl-llm-server--active-process nil
  "HTTP connection currently waiting for an asynchronous backend job.")
(defvar nl-llm-server-path-prefix "" "Prefix stripped from request paths.")
(defvar nl-llm-server-api-key nil "Optional bearer API key.")
(defvar nl-llm-server-metrics-enabled nil "Whether the metrics endpoint is enabled.")
(defvar nl-llm-server-metrics-state nil "Cumulative server metrics and current scrape bucket.")
(defvar nl-llm-server-prompt-cache nil "Bounded exact-prompt cache used by the deterministic backend.")
(defvar nl-llm-server-prompt-cache-order nil "Oldest-first keys for bounded prompt cache eviction.")
(defvar nl-llm-server-stream-sessions (make-hash-table :test #'equal)
  "Active and completed resumable SSE sessions indexed by conversation id.")
(defvar nl-llm-server-stream-jobs (make-hash-table :test #'equal)
  "Active asynchronous backend jobs indexed by conversation id.")
(defvar nl-llm-server-stream-cancelled (make-hash-table :test #'equal)
  "Conversation ids explicitly stopped before their current job returned.")
(defvar nl-llm-server-stream-gc-timer nil
  "Periodic timer that expires completed resumable streams.")
(defvar nl-llm-server--active-stream-id nil
  "Conversation id for the streaming request currently being generated.")
(defvar nl-llm-server--router-child-request nil
  "Non-nil while dispatching a request to a selected router child backend.")
(defvar nl-llm-server--wire-request-p nil
  "Non-nil while validating a JSON object received over HTTP.")
(defvar nl-llm-server-cors t "Whether CORS response headers are enabled.")
(defvar nl-llm-server-cors-origins "*" "Allowed CORS origins, comma separated, or `localhost'.")
(defvar nl-llm-server-cors-credentials t "Whether CORS credentials are allowed.")
(defvar nl-llm-server-cors-methods "GET, POST, DELETE, OPTIONS" "CORS allowed methods.")
(defvar nl-llm-server-cors-headers "*" "CORS allowed request headers.")
(defvar nl-llm-server-host "127.0.0.1" "Address on which the HTTP server listens.")
(defvar nl-llm-server-socket-path nil "Local socket path used by the listener, or nil.")
(defvar nl-llm-server-connection-timeout 3600
  "Seconds before an idle or incomplete client connection is closed.")
(defvar nl-llm-server-static-directory nil "Optional directory for static GET files.")
(defvar nl-llm-server-slot-save-directory nil
  "Directory enabling slot save actions, or nil when slot actions are disabled.")
(defvar nl-llm-server-start-time (float-time))
(defvar nl-llm-server-requests 0)
(defvar nl-llm-server-slots (make-hash-table :test #'equal))
(defvar nl-llm-server--slot-queues (make-hash-table :test #'eq)
  "Per-backend FIFO slot scheduler state.")
(defvar nl-llm-server--generation-jobs nil
  "Active asynchronous backend jobs, in request start order.")

(defun nl-llm-server--json-normalize (value)
  "Convert a parsed JSON VALUE into the service's plist representation."
  (cond
   ((hash-table-p value)
    (if (= (hash-table-count value) 0)
        '(:json-object t)
      (let (plist)
        (maphash (lambda (key item)
                   (push (cons (intern (concat ":" key))
                               (nl-llm-server--json-normalize item)) plist))
                 value)
        (append '(:json-object t)
                (apply #'append
                       (mapcar (lambda (pair) (list (car pair) (cdr pair)))
                               (nreverse plist)))))))
   ((consp value) (mapcar #'nl-llm-server--json-normalize value))
   (t value)))

(defun nl-llm-server--parse-json (text)
  "Parse JSON TEXT while preserving empty object and array shapes."
  (let ((normalized
         (nl-llm-server--json-normalize
         (json-parse-string text :object-type 'hash-table :array-type 'list
                             :null-object :json-null :false-object :json-false))))
    ;; Preserve an empty top-level array as distinct from a missing request
    ;; body.  Nested arrays stay lists for the existing backend protocol.
    (if (and (string-match-p "\\`[[:space:]]*\\[" text)
             (listp normalized) (not (nl-llm-server--json-object-p normalized)))
        (vconcat normalized)
      normalized)))

(defun nl-llm-server--json-parse-error-message (text)
  "Return b13726's nlohmann parse error for malformed JSON TEXT."
  (cond
   ((string-empty-p text)
    (concat "[json.exception.parse_error.101] parse error at line 1, column 1: "
            "attempting to parse an empty input; check that your input string "
            "or stream contains the expected JSON"))
   ((equal (string-trim text) "{")
    (concat "[json.exception.parse_error.101] parse error at line 1, column 2: "
            "syntax error while parsing object key - unexpected end of input; "
            "expected string literal"))
   ((equal (string-trim text) "{\"a\":}")
    (concat "[json.exception.parse_error.101] parse error at line 1, column 6: "
            "syntax error while parsing value - unexpected '}'; expected '[', "
            "'{', or a literal"))
   (t "Malformed JSON request body")))

(defun nl-llm-server--json-object-p (value)
  "Return non-nil when normalized VALUE is a JSON object."
  (and (consp value) (keywordp (car value))
       (or (eq (car value) :json-object)
           (and (not (memq (car value) '(:json-null :json-false)))
                (zerop (% (length value) 2))))))

(defun nl-llm-server--json-array-p (value)
  "Return non-nil when normalized VALUE is a JSON array."
  (or (null value)
      (and (consp value) (not (nl-llm-server--json-object-p value)))
      (and (vectorp value) (not (stringp value)))))

(defun nl-llm-server--json-true-p (value)
  "Return non-nil when parsed JSON VALUE represents true."
  (and value (not (eq value :json-false)) (not (eq value :json-null))))

(defun nl-llm-server--float32 (value)
  "Round numeric VALUE to the nearest representable IEEE float32 value."
  (if (or (not (floatp value)) (= value 0.0))
      value
    (let* ((negative (< value 0.0))
           (absolute (abs value))
           (exponent 0)
           (scaled absolute))
      (if (< absolute (expt 2.0 -126))
          (* (if negative -1.0 1.0)
             (/ (float (round (* absolute (expt 2.0 149))))
                (expt 2.0 149)))
        (while (>= scaled 2.0)
          (setq scaled (/ scaled 2.0)
                exponent (1+ exponent)))
        (while (< scaled 1.0)
          (setq scaled (* scaled 2.0)
                exponent (1- exponent)))
        (let ((mantissa (round (* scaled 8388608.0))))
          (when (= mantissa 16777216)
            (setq mantissa 8388608 exponent (1+ exponent)))
          (* (if negative -1.0 1.0)
             (* (float mantissa) (expt 2.0 (- exponent 23)))))))))

(defun nl-llm-server--float32-tree (value)
  "Round every float in VALUE's tree to IEEE float32 precision."
  (cond
   ((floatp value) (nl-llm-server--float32 value))
   ((and (consp value) (keywordp (car value)))
    (let ((result nil))
      (while value
        (setq result (nconc result
                            (list (car value)
                                  (nl-llm-server--float32-tree (cadr value))))
              value (cddr value)))
      result))
   ((consp value) (mapcar #'nl-llm-server--float32-tree value))
   ((vectorp value) (vconcat (mapcar #'nl-llm-server--float32-tree (append value nil))))
   (t value)))

(defun nl-llm-server--content-text (content)
  "Return the text part of message CONTENT for the test backend."
  (cond
   ((stringp content) content)
   ((or (null content) (eq content :json-null)) "")
   ((and (listp content) (not (nl-llm-server--json-object-p content)))
    (mapconcat (lambda (item)
                 (cond ((stringp item) item)
                       ((nl-llm-server--json-object-p item)
                        (or (plist-get item :text) ""))
                       (t ""))) content ""))
   (t "")))

(defun nl-llm-server--tokenize-input (content add-special)
  "Tokenize mixed CONTENT using b13726's string and token array rules."
  (let ((tokenize (plist-get nl-llm-server-backend :tokenize)))
    (if (stringp content)
        (funcall tokenize content add-special)
      (let ((first t) tokens)
        (dolist (part content)
          (if (stringp part)
              (dolist (token (funcall tokenize
                                      part (and first add-special)))
                (push token tokens))
            (push (cond ((eq part :json-false) 0)
                        ((eq part t) 1)
                        (t (truncate part)))
                  tokens))
          (setq first nil))
        (nreverse tokens)))))

(defun nl-llm-server--token-id (value)
  "Convert numeric or boolean token VALUE as b13726 does."
  (cond ((eq value :json-false) 0)
        ((eq value t) 1)
        ((numberp value) (truncate value))
        (t value)))

(defun nl-llm-server--token-array-items (tokens)
  "Return TOKENS as a list while preserving JSON array order."
  (if (and (vectorp tokens) (not (stringp tokens)))
      (append tokens nil)
    tokens))

(defun nl-llm-server--invalid-token-array-item (content)
  "Return the first invalid scalar in mixed token CONTENT, or nil."
  (catch 'invalid
    (dolist (part content)
      (unless (or (stringp part) (numberp part) (eq part t)
                  (eq part :json-false))
        (throw 'invalid part)))))

(defun nl-llm-server--invalid-detokenize-item (tokens)
  "Return the first nonnumeric, nonboolean item in TOKENS, or nil."
  (catch 'invalid
    (dolist (token tokens)
      (unless (or (numberp token) (eq token t) (eq token :json-false))
        (throw 'invalid token)))))

(defun nl-llm-server--messages-validation-error (messages)
  "Return b13726's validation error response for MESSAGES, or nil."
  (let* ((is-array (or (and (listp messages)
                            (not (nl-llm-server--json-object-p messages)))
                       (and (vectorp messages) (not (stringp messages)))))
         (items (if (and is-array (vectorp messages))
                    (append messages nil) messages))
         (message-error
          (if (not is-array)
              "Expected 'messages' to be an array"
            (let ((validation-error nil))
              (dolist (message items)
                (unless validation-error
                  (let* ((object (nl-llm-server--json-object-p message))
                         (role (and object (plist-get message :role)))
                         (role (if (stringp role) role ""))
                         (has-content (and object (plist-member message :content)))
                         (has-tools (and object (plist-member message :tool_calls)))
                         (content (and has-content (plist-get message :content))))
                    (setq validation-error
                          (cond
                           ((and (not (equal role "assistant")) (not has-content))
                            "All non-assistant messages must contain 'content'")
                           ((and (equal role "assistant") (not has-content) (not has-tools))
                            "Assistant message must contain either 'content' or 'tool_calls'!")
                           ((and has-content
                                 (not (or (stringp content) (eq content :json-null)
                                          (and (listp content)
                                               (not (nl-llm-server--json-object-p content)))
                                          (and (vectorp content) (not (stringp content)))))
                            "Expected 'content' to be a string or an array")))))))
              validation-error))))
    (when message-error
      (list 400 (list :error
                      (list :code 400 :message message-error
                            :type "invalid_request_error")) nil))))

(defun nl-llm-server--json-dump-reference (value)
  "Dump normalized JSON VALUE with b13726's sorted object keys."
  (cond
   ((eq value :json-null) "null")
   ((eq value :json-false) "false")
   ((eq value t) "true")
   ((or (stringp value) (numberp value)) (json-encode value))
   ((nl-llm-server--json-object-p value)
    (let ((tail (if (eq (car value) :json-object) (cddr value) value)) entries)
      (while tail
        (push (cons (substring (symbol-name (car tail)) 1) (cadr tail)) entries)
        (setq tail (cddr tail)))
      (let ((type-entry (assoc "type" entries)))
        (when type-entry
          (setq entries (cons type-entry (delq type-entry entries)))))
      (concat "{" (mapconcat
                    (lambda (entry)
                      (concat (json-encode (car entry)) ":"
                              (nl-llm-server--json-dump-reference (cdr entry))))
                    entries ",") "}")))
   ((nl-llm-server--json-array-p value)
    (concat "[" (mapconcat #'nl-llm-server--json-dump-reference
                            (if (vectorp value) (append value nil) value) ",") "]"))
   (t (json-encode value))))

(defun nl-llm-server--server-error-route (message)
  "Return b13726's server-error route for MESSAGE."
  (list 500 (cdr (nl-llm-server--error 500 message 500 "server_error")) nil))

(defun nl-llm-server--invalid-request-route (message)
  "Return b13726's invalid-request route for MESSAGE."
  (list 400 (cdr (nl-llm-server--error 400 message 400 "invalid_request_error")) nil))

(defun nl-llm-server--message-parser-error (messages)
  "Return the exception text from b13726 parsing MESSAGES, or nil."
  (let ((error-text
         (catch 'bad-message
           (unless (nl-llm-server--json-array-p messages)
             (throw 'bad-message
                    (concat "Expected 'messages' to be an array, got "
                            (nl-llm-server--json-dump-reference messages))))
           (dolist (message (if (vectorp messages) (append messages nil) messages))
             (unless (nl-llm-server--json-object-p message)
               (throw 'bad-message (concat "Expected 'message' to be an object, got "
                                            (nl-llm-server--json-dump-reference message))))
             (unless (plist-member message :role)
               (throw 'bad-message (concat "Missing 'role' in message: "
                                            (nl-llm-server--json-dump-reference message))))
             (unless (stringp (plist-get message :role))
               (throw 'bad-message
                      (format "[json.exception.type_error.302] type must be string, but is %s"
                              (nl-llm-server--json-type (plist-get message :role)))))
             (let ((has-content (plist-member message :content))
                   (has-calls (plist-member message :tool_calls)))
               (when has-content
                 (let ((bad (nl-llm-server--message-content-parser-error
                             (plist-get message :content))))
                   (when bad (throw 'bad-message bad))))
               (when has-calls
                 (let ((bad (nl-llm-server--tool-calls-parser-error
                             (plist-get message :tool_calls))))
                   (when bad (throw 'bad-message bad))))
               (unless (or has-content has-calls)
                 (throw 'bad-message
                        (concat "Expected 'content' or 'tool_calls' (ref: "
                                "https://github.com/ggml-org/llama.cpp/issues/8367 & "
                                "https://github.com/ggml-org/llama.cpp/issues/12279)")))
               (dolist (key '(:reasoning_content :name :tool_call_id))
                 (when (and (plist-member message key)
                            (not (stringp (plist-get message key))))
                   (throw 'bad-message
                          (format "[json.exception.type_error.302] type must be string, but is %s"
                                  (nl-llm-server--json-type (plist-get message key))))))))
           nil)))
    (when error-text (concat "Failed to parse messages: " error-text))))

(defun nl-llm-server--openai-content-error (messages)
  "Return server-common's content part validation error for MESSAGES."
  (catch 'bad-content
    (dolist (message (if (vectorp messages) (append messages nil) messages))
      (when (nl-llm-server--json-object-p message)
        (let ((content (plist-get message :content)))
          (when (nl-llm-server--json-array-p content)
            (dolist (part (if (vectorp content) (append content nil) content))
              (let ((type (and (nl-llm-server--json-object-p part)
                               (plist-get part :type))))
                (unless (member type '("text" "tool_reference" "media_marker"
                                       "image_url" "input_audio" "input_video"
                                       "video_url"))
                  (throw 'bad-content "unsupported content[].type"))))))))
    nil))

(defun nl-llm-server--message-content-parser-error (content)
  "Return b13726's common-chat parser error for CONTENT."
  (cond
   ((or (stringp content) (eq content :json-null)) nil)
   ((not (nl-llm-server--json-array-p content))
    (concat "Invalid 'content' type: expected string or array, got "
            (nl-llm-server--json-dump-reference content)
            " (ref: https://github.com/ggml-org/llama.cpp/issues/8367)"))
   (t
    (catch 'bad-part
      (dolist (part (if (vectorp content) (append content nil) content))
        (unless (and (nl-llm-server--json-object-p part) (plist-member part :type))
          (throw 'bad-part (concat "Missing content part type: "
                                   (nl-llm-server--json-dump-reference part))))
        (let ((type (plist-get part :type)))
          (unless (stringp type)
            (throw 'bad-part
                   (format "[json.exception.type_error.302] type must be string, but is %s"
                           (nl-llm-server--json-type type))))
          (cond
           ((member type '("text" "media_marker"))
            (unless (plist-member part :text)
              (throw 'bad-part "[json.exception.out_of_range.403] key 'text' not found"))
            (unless (stringp (plist-get part :text))
              (throw 'bad-part
                     (format "[json.exception.type_error.302] type must be string, but is %s"
                             (nl-llm-server--json-type (plist-get part :text))))))
           ((equal type "tool_reference")
            (unless (plist-member part :name)
              (throw 'bad-part "[json.exception.out_of_range.403] key 'name' not found"))
            (unless (stringp (plist-get part :name))
              (throw 'bad-part
                     (format "[json.exception.type_error.302] type must be string, but is %s"
                             (nl-llm-server--json-type (plist-get part :name))))))
           ;; Media parts are consumed by server-common's media loader before
           ;; common-chat parsing.  Keep them here; the route reports the
           ;; model-capability error at the same stage as llama-server.
           ((member type '("image_url" "input_audio" "input_video" "video_url")) nil)
           (t (throw 'bad-part (concat "Unsupported content part type: "
                                       (nl-llm-server--json-dump-reference type)))))))
      nil))))

(defun nl-llm-server--tool-calls-parser-error (calls)
  "Return b13726's common-chat parser error for tool CALLS."
  (let ((items (cond
                ((eq calls :json-null) nil)
                ((nl-llm-server--json-array-p calls)
                 (if (vectorp calls) (append calls nil) calls))
                ((nl-llm-server--json-object-p calls)
                 (let ((tail (if (eq (car calls) :json-object)
                                 (cddr calls) calls)) values)
                   (while tail
                     (push (cadr tail) values)
                     (setq tail (cddr tail)))
                   (nreverse values)))
                (t (list calls)))))
    (catch 'bad-call
      (dolist (call items)
        (unless (and (nl-llm-server--json-object-p call) (plist-member call :type))
          (throw 'bad-call (concat "Missing tool call type: "
                                   (nl-llm-server--json-dump-reference call))))
        (unless (equal (plist-get call :type) "function")
          (throw 'bad-call (concat "Unsupported tool call type: "
                                   (nl-llm-server--json-dump-reference call))))
        (unless (and (nl-llm-server--json-object-p call) (plist-member call :function))
          (throw 'bad-call (concat "Missing tool call function: "
                                   (nl-llm-server--json-dump-reference call))))
        (let ((function (plist-get call :function)))
          (unless (and (nl-llm-server--json-object-p function) (plist-member function :name))
            (throw 'bad-call (concat "Missing tool call name: "
                                     (nl-llm-server--json-dump-reference call))))
          (unless (stringp (plist-get function :name))
            (throw 'bad-call
                   (format "[json.exception.type_error.302] type must be string, but is %s"
                           (nl-llm-server--json-type (plist-get function :name)))))
          (unless (plist-member function :arguments)
            (throw 'bad-call "[json.exception.out_of_range.403] key 'arguments' not found")))
        (when (and (plist-member call :id)
                   (not (stringp (plist-get call :id)))
                   (not (eq (plist-get call :id) :json-null)))
          (throw 'bad-call
                 (format "[json.exception.type_error.302] type must be string, but is %s"
                         (nl-llm-server--json-type (plist-get call :id))))))
      nil)))

(defun nl-llm-server--tools-parser-error (tools)
  "Return b13726's wrapped tool parser error for TOOLS, or nil."
  (unless (eq tools :json-null)
    (let ((error-text
           (cond
            ((not (nl-llm-server--json-array-p tools))
             (concat "Expected 'tools' to be an array, got "
                     (nl-llm-server--json-dump-reference tools)))
            (t
             (catch 'bad-tool
               (dolist (tool (if (vectorp tools) (append tools nil) tools))
                 (unless (and (nl-llm-server--json-object-p tool)
                              (plist-member tool :type))
                   (throw 'bad-tool
                          (concat "Missing tool type: "
                                  (nl-llm-server--json-dump-reference tool))))
                 (unless (equal (plist-get tool :type) "function")
                   (throw 'bad-tool
                          (concat "Unsupported tool type: "
                                  (nl-llm-server--json-dump-reference tool))))
                 (unless (plist-member tool :function)
                   (throw 'bad-tool
                          (concat "Missing tool function: "
                                  (nl-llm-server--json-dump-reference tool))))
                 (let* ((function (plist-get tool :function))
                        (defer (if (and (nl-llm-server--json-object-p function)
                                        (plist-member function :defer_loading))
                                   (plist-get function :defer_loading)
                                 (or (plist-get tool :defer_loading) :json-false))))
                   (unless (and (nl-llm-server--json-object-p function)
                                (plist-member function :name))
                     (throw 'bad-tool
                            "[json.exception.out_of_range.403] key 'name' not found"))
                   (unless (stringp (plist-get function :name))
                     (throw 'bad-tool
                            (format (concat "[json.exception.type_error.302] "
                                            "type must be string, but is %s")
                                    (nl-llm-server--json-type
                                     (plist-get function :name)))))
                   (unless (eq defer t) (unless (eq defer :json-false)
                     (throw 'bad-tool
                            (concat "Expected 'defer_loading' to be a boolean, got "
                                    (nl-llm-server--json-dump-reference defer)))))))
               nil)))))
      (when error-text
        (concat "Failed to parse tools: " error-text "; tools = "
                (nl-llm-server--json-dump-pretty tools 0))))))

(defun nl-llm-server--json-dump-pretty (value depth)
  "Pretty-print normalized JSON VALUE at indentation DEPTH like nlohmann."
  (cond
   ((nl-llm-server--json-object-p value)
    (let ((tail (if (eq (car value) :json-object) (cddr value) value)) entries)
      (while tail
        (push (cons (substring (symbol-name (car tail)) 1) (cadr tail)) entries)
        (setq tail (cddr tail)))
      (let ((type-entry (assoc "type" entries)))
        (when type-entry
          (setq entries (cons type-entry (delq type-entry entries)))))
      (if (null entries) "{}"
        (concat "{\n"
                (mapconcat (lambda (entry)
                             (concat (make-string (* 2 (1+ depth)) ? )
                                     (json-encode (car entry)) ": "
                                     (nl-llm-server--json-dump-pretty
                                      (cdr entry) (1+ depth))))
                           entries ",\n")
                "\n" (make-string (* 2 depth) ? ) "}"))))
   ((nl-llm-server--json-array-p value)
    (let ((items (if (and (vectorp value) (not (stringp value)))
                     (append value nil) value)))
      (if (null items) "[]"
      (concat "[\n"
              (mapconcat (lambda (item)
                           (concat (make-string (* 2 (1+ depth)) ? )
                                   (nl-llm-server--json-dump-pretty item (1+ depth))))
                         items ",\n")
              "\n" (make-string (* 2 depth) ? ) "]"))))
   (t (nl-llm-server--json-dump-reference value))))

(defun nl-llm-server--schema-hard-range-error (name key value)
  "Return a b13726 hard range error for schema KEY and numeric VALUE."
  (let* ((range
          (cond
           ((member key '(:n_indent :n_discard :n_cache_reuse
                          :repeat_last_n :dry_allowed_length
                          :dry_penalty_last_n :min_keep))
            (list 0 2147483647 'integer))
           ((member key '(:n_predict :max_completion_tokens :max_tokens :n_keep
                          :reasoning_budget_tokens :sse_ping_interval))
            (list -1 2147483647 'integer))
           ((memq key '(:n :n_cmpl))
            (list 1 (or (plist-get
                         (funcall (plist-get nl-llm-server-backend :model-info))
                         :n-slots) 1) 'integer))
           ((eq key :adaptive_decay) (list 0.0 0.99 'float))))
         (converted (and range
                         (if (eq (nth 2 range) 'integer)
                             (nl-llm-server--json-int32 value)
                           (float value)))))
    (when (and range (or (< converted (car range))
                         (> converted (nth 1 range))))
      (nl-llm-server--invalid-request-route
       (format "Field '%s': Value must be between %s <= value <= %s, but got %s"
               name
               (if (eq (nth 2 range) 'float) (format "%.6f" (car range))
                 (number-to-string (car range)))
               (if (eq (nth 2 range) 'float) (format "%.6f" (nth 1 range))
                 (number-to-string (nth 1 range)))
               (if (eq (nth 2 range) 'float) (format "%.6f" converted)
                 (number-to-string converted)))))))

(defun nl-llm-server--schema-alias-overridden-p (body key &optional path)
  "Return non-nil when BODY supplies the primary alias for KEY at PATH."
  (pcase key
    (:logprobs (plist-member body :n_probs))
    (:max_completion_tokens (plist-member body :n_predict))
    (:max_tokens (and (not (equal path "/v1/messages"))
                      (or (plist-member body :n_predict)
                          (plist-member body :max_completion_tokens))))
    (:n (plist-member body :n_cmpl))))

(defun nl-llm-server--json-schema-error (body path)
  "Return b13726's JSON schema validation error for BODY and PATH."
  (let ((schema (plist-get body :json_schema)))
    (when (and (not (equal path "/v1/messages"))
               (plist-member body :json_schema)
               (not (plist-member body :grammar))
               (not (eq schema :json-null))
               (not (eq schema t)))
      (cond
       ((eq schema :json-false)
        (nl-llm-server--invalid-request-route
         (concat "Field 'json_schema': \"json_schema\": "
                 "JSON schema conversion failed:\n"
                 "JSON schema error at #: false schema is not supported")))
       ((not (nl-llm-server--json-object-p schema))
        (nl-llm-server--invalid-request-route
         (concat "Field 'json_schema': \"json_schema\": "
                 "JSON schema conversion failed:\n"
                 "JSON schema error at #: schema must be an object")))
       ((and (stringp (plist-get schema :type))
             (member path '("/v1/chat/completions" "/v1/responses"))
             (not (member (plist-get schema :type)
                          '("object" "string" "array" "integer"
                            "number" "boolean" "null"))))
        (nl-llm-server--invalid-request-route
         (concat "Unable to generate parser for this template. "
                 "Automatic parser generation failed: JSON schema "
                 "error at #: unrecognized type " (plist-get schema :type))))
       ((member path '("/v1/chat/completions" "/v1/responses"))
        (nl-llm-server--invalid-request-route
         "Failed to initialize samplers: std::exception"))))))

(defun nl-llm-server--grammar-error (body path)
  "Return b13726's sampler initialization error for invalid grammar text."
  (let ((grammar (plist-get body :grammar)))
    (when (and (not (equal path "/v1/messages"))
               (stringp grammar) (not (string-empty-p grammar))
               (not (or (string-prefix-p "%llguidance" grammar)
                        (string-match-p
                         "\\(?:\\`\\|[\r\n]\\)[ \t]*root[ \t]*::="
                         grammar))))
      (nl-llm-server--invalid-request-route
       "Failed to initialize samplers: failed to parse grammar"))))

(defun nl-llm-server--samplers-type-error (body path)
  "Return the schema error for nonstring names in BODY's samplers array."
  (let ((samplers (plist-get body :samplers)))
    (when (and (not (equal path "/v1/messages"))
               (plist-member body :samplers)
               (nl-llm-server--json-array-p samplers))
      (catch 'invalid
        (dolist (sampler (if (vectorp samplers) (append samplers nil) samplers))
          (unless (stringp sampler)
            (throw 'invalid
                   (nl-llm-server--invalid-request-route
                    (format (concat "Field 'samplers': "
                                    "[json.exception.type_error.302] "
                                    "type must be string, but is %s")
                            (nl-llm-server--json-type sampler))))))
        nil))))

(defun nl-llm-server--schema-type-error (body path)
  "Return the first b13726 server-schema error in BODY for PATH."
  (when (and (nl-llm-server--json-object-p body)
             (member path '("/completion" "/v1/completions"
                            "/v1/chat/completions" "/v1/responses"
                            "/v1/messages")))
    (let* ((json-schema-error (nl-llm-server--json-schema-error body path))
           (body (if (and (equal path "/v1/responses")
                         (plist-member body :max_output_tokens)
                         (not (eq (plist-get body :max_output_tokens) :json-null)))
                    (let ((copy (copy-sequence body)))
                      (setq copy (plist-put copy :max_tokens
                                            (plist-get body :max_output_tokens)))
                      (setq copy (plist-put copy :max_output_tokens nil))
                      copy)
                  body))
           (fields
            (if (equal path "/v1/messages")
                '(("stream" :stream boolean)
                  ("max_tokens" :max_tokens number)
                  ("top_k" :top_k number) ("top_p" :top_p number)
                  ("temperature" :temperature number))
              '(("verbose" :verbose boolean)
             ("timings_per_token" :timings_per_token boolean)
             ("stream" :stream boolean)
             ("cache_prompt" :cache_prompt boolean)
             ("return_tokens" :return_tokens boolean)
             ("return_progress" :return_progress boolean)
             ("sse_ping_interval" :sse_ping_interval number)
             ("n_predict" :n_predict number)
             ("max_completion_tokens" :max_completion_tokens number)
             ("max_tokens" :max_tokens number)
             ("n_indent" :n_indent number) ("n_keep" :n_keep number)
             ("n_discard" :n_discard number)
             ("n_cmpl" :n_cmpl number) ("n" :n number)
             ("n_cache_reuse" :n_cache_reuse number)
             ("t_max_predict_ms" :t_max_predict_ms number)
             ("top_k" :top_k number) ("top_p" :top_p number)
             ("min_p" :min_p number) ("top_n_sigma" :top_n_sigma number)
             ("xtc_probability" :xtc_probability number)
             ("xtc_threshold" :xtc_threshold number)
             ("typical_p" :typical_p number) ("temperature" :temperature number)
             ("dynatemp_range" :dynatemp_range number)
             ("dynatemp_exponent" :dynatemp_exponent number)
             ("repeat_last_n" :repeat_last_n number)
             ("repeat_penalty" :repeat_penalty number)
             ("frequency_penalty" :frequency_penalty number)
             ("presence_penalty" :presence_penalty number)
             ("dry_multiplier" :dry_multiplier number) ("dry_base" :dry_base number)
             ("dry_allowed_length" :dry_allowed_length number)
             ("dry_penalty_last_n" :dry_penalty_last_n number)
             ("mirostat" :mirostat number) ("mirostat_tau" :mirostat_tau number)
             ("mirostat_eta" :mirostat_eta number)
             ("adaptive_target" :adaptive_target number)
             ("adaptive_decay" :adaptive_decay number) ("seed" :seed number)
             ("n_probs" :n_probs number) ("logprobs" :logprobs number)
             ("min_keep" :min_keep number)
             ("backend_sampling" :backend_sampling boolean)
             ("post_sampling_probs" :post_sampling_probs boolean)))))
      (catch 'invalid
        (when (and (plist-member body :prompt)
                   (member path '("/completion" "/v1/completions"))
                   (nl-llm-server--prompt-input-error (plist-get body :prompt)))
          (throw 'invalid
                 (nl-llm-server--invalid-request-route
                  (nl-llm-server--prompt-input-error (plist-get body :prompt)))))
        (let ((stream-options (plist-get body :stream_options)))
          (when (and (nl-llm-server--json-object-p stream-options)
                     (plist-member stream-options :include_usage)
                     (not (memq (plist-get stream-options :include_usage)
                                '(nil t :json-false :json-null))))
            (throw 'invalid
                   (nl-llm-server--invalid-request-route
                    (format (concat "Field 'include_usage': "
                                    "[json.exception.type_error.302] "
                                    "type must be boolean, but is %s")
                            (nl-llm-server--json-type
                             (plist-get stream-options :include_usage)))))))
        (dolist (field fields)
          (let* ((name (car field)) (key (cadr field)) (expected (caddr field)))
            (when (and (plist-member body key)
                       (not (nl-llm-server--schema-alias-overridden-p body key path))
                       (not (or (memq (plist-get body key) '(:json-null :null))
                                (and (null (plist-get body key))
                                     (not nl-llm-server--wire-request-p))))
                       (not (pcase expected
                              ('number (or (numberp (plist-get body key))
                                           (memq (plist-get body key)
                                                 '(t :json-false :false))))
                              ('boolean (memq (plist-get body key)
                                              '(t :json-false :false)))
                              ('string (stringp (plist-get body key))))))
              (throw 'invalid
                     (nl-llm-server--invalid-request-route
                      (format "Field '%s': [json.exception.type_error.302] type must be %s, but is %s"
                              name (symbol-name expected)
                              (nl-llm-server--json-type (plist-get body key))))))
            (when (and (plist-member body key)
                       (not (nl-llm-server--schema-alias-overridden-p body key path))
                       (not (or (memq (plist-get body key) '(:json-null :null))
                                (and (null (plist-get body key))
                                     (not nl-llm-server--wire-request-p))))
                       (or (numberp (plist-get body key))
                           (memq (plist-get body key) '(t :json-false :false))))
              (let ((range-error
                     (nl-llm-server--schema-hard-range-error
                      name key (plist-get body key))))
                (when range-error (throw 'invalid range-error))))))
        (when (and (not (equal path "/v1/messages"))
                   (plist-member body :lora)
                   (not (eq (plist-get body :lora) :json-null))
                   (not (nl-llm-server--json-array-p (plist-get body :lora))))
          (throw 'invalid
                 (nl-llm-server--invalid-request-route
                  (concat "Field 'lora': Error: 'lora' must be an array of objects "
                          "with 'id' and 'scale' fields"))))
        (when (and (plist-member body :dry_sequence_breakers)
                   (not (eq (plist-get body :dry_sequence_breakers) :json-null))
                   (not (and (nl-llm-server--json-array-p
                              (plist-get body :dry_sequence_breakers))
                             (plist-get body :dry_sequence_breakers))))
          (throw 'invalid
                 (nl-llm-server--invalid-request-route
                  (concat "Field 'dry_sequence_breakers': Error: dry_sequence_breakers "
                          "must be a non-empty array of strings"))))
        (when json-schema-error (throw 'invalid json-schema-error))
        (let ((grammar-error (nl-llm-server--grammar-error body path)))
          (when grammar-error (throw 'invalid grammar-error)))
        (unless (equal path "/v1/messages")
          (dolist (field '(("grammar_lazy" :grammar_lazy boolean)
                           ("reasoning_format" :reasoning_format string)
                           ("echo" :echo boolean)
                           ("reasoning_control" :reasoning_control boolean)
                           ("reasoning_budget_tokens" :reasoning_budget_tokens number)
                           ("reasoning_budget_start_tag" :reasoning_budget_start_tag string)
                           ("reasoning_budget_message" :reasoning_budget_message string)))
            (let ((name (car field)) (key (cadr field)) (expected (caddr field)))
              (when (and (plist-member body key)
                         (not (or (eq (plist-get body key) :json-null)
                                  (and (null (plist-get body key))
                                       (not nl-llm-server--wire-request-p))))
                         (not (pcase expected
                                ('number (numberp (plist-get body key)))
                                ('boolean (memq (plist-get body key)
                                                '(t :json-false :false)))
                                ('string (stringp (plist-get body key))))))
                (throw 'invalid
                       (nl-llm-server--invalid-request-route
                        (format "Field '%s': [json.exception.type_error.302] type must be %s, but is %s"
                                name (symbol-name expected)
                                (nl-llm-server--json-type (plist-get body key))))))
              (when (eq key :reasoning_format)
                (let ((reasoning-error
                       (nl-llm-server--reasoning-format-error body path)))
                  (when reasoning-error
                    (throw 'invalid reasoning-error)))))))
        (when (and (not (equal path "/v1/messages"))
                   (plist-member body :ignore_eos)
                   (not (or (eq (plist-get body :ignore_eos) :json-null)
                            (and (null (plist-get body :ignore_eos))
                                 (not nl-llm-server--wire-request-p))
                            (memq (plist-get body :ignore_eos)
                                  '(t :json-false :false)))))
          (throw 'invalid
                 (nl-llm-server--invalid-request-route
                  (format (concat "Field 'ignore_eos': "
                                  "[json.exception.type_error.302] "
                                  "type must be boolean, but is %s")
                          (nl-llm-server--json-type
                           (plist-get body :ignore_eos))))))
        (let ((stop-error
               (nl-llm-server--stop-input-error
                body (if (equal path "/v1/messages")
                         :stop_sequences :stop))))
          (when stop-error
            (throw 'invalid (nl-llm-server--invalid-request-route stop-error))))
        (let ((samplers-error (nl-llm-server--samplers-type-error body path)))
          (when samplers-error (throw 'invalid samplers-error)))
        (when (and (plist-member body :prompt)
                   (member path '("/completion" "/v1/completions"))
                   (nl-llm-server--prompt-input-error (plist-get body :prompt)))
          (throw 'invalid
                 (nl-llm-server--invalid-request-route
                  (nl-llm-server--prompt-input-error (plist-get body :prompt)))))
        nil))))

(defun nl-llm-server--chat-option-error (body path)
  "Return b13726's chat parameter parsing error for BODY and PATH."
  (when (and (nl-llm-server--json-object-p body)
             (member path '("/v1/chat/completions" "/apply-template")))
    (let ((messages (plist-get body :messages))
          (tools (plist-get body :tools))
          (choice (plist-get body :tool_choice)))
      (cond
       ((and (plist-member body :json_schema)
             (not (eq (plist-get body :json_schema) :json-null))
             (stringp (plist-get body :grammar))
             (not (string-empty-p (plist-get body :grammar))))
        (nl-llm-server--server-error-route
         "Cannot use both json_schema and grammar"))
       ((not (plist-member body :messages))
        (nl-llm-server--invalid-request-route "'messages' is required"))
       ((nl-llm-server--messages-validation-error messages)
        (nl-llm-server--messages-validation-error messages))
       ((and (member path '("/v1/chat/completions" "/apply-template"))
             (nl-llm-server--openai-content-error messages))
        (nl-llm-server--invalid-request-route
         (nl-llm-server--openai-content-error messages)))
       ((nl-llm-server--message-parser-error messages)
        (nl-llm-server--server-error-route
         (nl-llm-server--message-parser-error messages)))
       ((and (plist-member body :tools)
             (nl-llm-server--tools-parser-error tools))
        (nl-llm-server--server-error-route
         (nl-llm-server--tools-parser-error tools)))
       ((and (plist-member body :tool_choice)
             (not (eq choice :json-null))
             (not (member choice '("auto" "none" "required")))
             (not (and (nl-llm-server--json-object-p choice)
                       (member (plist-get choice :type)
                               '("function" "allowed_tools")))))
        (nl-llm-server--invalid-request-route
         (concat "Invalid tool_choice: "
                 (nl-llm-server--json-dump-reference choice))))
       ((and (plist-member body :reasoning_format)
             (not (stringp (plist-get body :reasoning_format))))
        (nl-llm-server--invalid-request-route
         (format "[json.exception.type_error.302] type must be string, but is %s"
                 (nl-llm-server--json-type
                  (plist-get body :reasoning_format)))))
       ((nl-llm-server--reasoning-format-error body path)
        (nl-llm-server--reasoning-format-error body path))
       ((and (plist-member body :top_logprobs)
             (not (eq (plist-get body :top_logprobs) :json-null))
             (not (eq (plist-get body :logprobs) t)))
        (nl-llm-server--invalid-request-route
         "top_logprobs requires logprobs to be set to true"))))))

(defun nl-llm-server--reasoning-format-error (body path)
  "Return b13726's error for an unknown reasoning format in BODY."
  (let ((format-value (plist-get body :reasoning_format)))
    (when (and (member path '("/completion" "/v1/completions"
                              "/v1/chat/completions" "/v1/responses"
                              "/apply-template"))
               (or (not (member path '("/completion" "/v1/completions")))
                   (plist-member body :prompt))
               (or (not (equal path "/v1/chat/completions"))
                   (plist-member body :messages))
               (or (not (equal path "/v1/responses"))
                   (plist-member body :input))
               (stringp format-value)
               (not (member format-value '("none" "auto" "deepseek"
                                            "deepseek-legacy"))))
      (if (member path '("/v1/chat/completions" "/v1/responses"
                         "/apply-template"))
          (nl-llm-server--server-error-route
           (concat "Unknown reasoning format: " format-value))
        (nl-llm-server--invalid-request-route
         (concat "Field 'reasoning_format': Unknown reasoning format: "
                 format-value))))))

(defun nl-llm-server--media-input-error (body path)
  "Return the reference error for media inputs unavailable to this backend."
  (when (and (member path '("/v1/chat/completions" "/apply-template"))
             (nl-llm-server--json-object-p body)
             (nl-llm-server--json-array-p (plist-get body :messages)))
    (catch 'unsupported-media
      (dolist (message (if (vectorp (plist-get body :messages))
                           (append (plist-get body :messages) nil)
                         (plist-get body :messages)))
        (when (nl-llm-server--json-object-p message)
          (let ((content (plist-get message :content)))
            (when (nl-llm-server--json-array-p content)
              (dolist (part (if (vectorp content) (append content nil) content))
                (when (nl-llm-server--json-object-p part)
                  (let ((type (plist-get part :type)))
                    (when (member type '("image_url" "input_audio"
                                         "input_video" "video_url"))
                      (throw 'unsupported-media
                             (nl-llm-server--server-error-route
                              (format "%s input is not supported - hint: if this is unexpected, you may need to provide the mmproj"
                                      (if (equal type "image_url") "image"
                                        (if (equal type "input_audio") "audio"
                                          "video"))))))))))))
      nil))))

(defun nl-llm-server--responses-conversion-error (body)
  "Return errors raised while b13726 converts Responses BODY to chat JSON."
  (when (nl-llm-server--json-object-p body)
    (cond
     ((not (plist-member body :input))
      (nl-llm-server--invalid-request-route "'input' is required"))
     ((not (or (stringp (plist-get body :input))
               (nl-llm-server--json-array-p (plist-get body :input))))
      (nl-llm-server--invalid-request-route
       "'input' must be a string or array of objects"))
     ((and (nl-llm-server--json-array-p (plist-get body :input))
           (let ((items (plist-get body :input)))
             (cl-some (lambda (item)
                        (or (not (nl-llm-server--json-object-p item))
                            (nl-llm-server--responses-item-error item)))
                      (if (vectorp items) (append items nil) items))))
      (let* ((items (plist-get body :input))
             (item (cl-find-if
                    (lambda (value)
                      (or (not (nl-llm-server--json-object-p value))
                          (nl-llm-server--responses-item-error value)))
                    (if (vectorp items) (append items nil) items))))
        (nl-llm-server--invalid-request-route
         (if (nl-llm-server--json-object-p item)
             (nl-llm-server--responses-item-error item)
           "Cannot determine type of 'item'"))))
     ((and (plist-member body :tools)
           (not (nl-llm-server--json-array-p (plist-get body :tools))))
      (nl-llm-server--invalid-request-route
       "'tools' must be an array of objects"))
     ((and (plist-member body :tool_choice)
           (let ((choice (plist-get body :tool_choice)))
             (and (not (eq choice :json-null))
                  (not (member choice '("auto" "none" "required")))
                  (not (and (nl-llm-server--json-object-p choice)
                            (member (plist-get choice :type)
                                    '("function" "allowed_tools")))))))
      (nl-llm-server--invalid-request-route
       (concat "Invalid tool_choice: "
               (nl-llm-server--json-dump-reference
                (plist-get body :tool_choice)))))
     ((and (plist-member body :reasoning_format)
           (not (stringp (plist-get body :reasoning_format))))
      (nl-llm-server--invalid-request-route
       (format "[json.exception.type_error.302] type must be string, but is %s"
               (nl-llm-server--json-type (plist-get body :reasoning_format)))))
     ((and (plist-member body :top_logprobs)
           (not (eq (plist-get body :top_logprobs) :json-null))
           (not (eq (plist-get body :logprobs) t)))
      (nl-llm-server--invalid-request-route
       "top_logprobs requires logprobs to be set to true")))))

(defun nl-llm-server-test--tokenize (text)
  "Tokenize TEXT with b13726's test vocabulary hash procedure."
  (let* ((bytes (encode-coding-string text 'utf-8 t))
         (size (length bytes)) (offset 0) tokens)
    (while (< offset size)
      (let ((end (min size (+ offset 5))) (hash 0))
        (while (< offset end)
          (setq hash (mod (+ (* hash 31) (aref bytes offset)) 8)
                offset (1+ offset)))
        (push hash tokens)))
    (nreverse tokens)))

(defun nl-llm-server-test--slot-action (action id filename directory)
  "Run ACTION for the deterministic empty-cache test slot.
This exercises the save file protocol without pretending to contain KV data."
  (let ((path (and filename (expand-file-name filename directory)))
        (empty-state (apply #'unibyte-string
                            '(113 115 103 103 4 0 0 0 4 0 0 0 255 255 255 255
                              1 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0))))
    (cond
     ((equal action "save")
      (make-directory directory t)
      (with-temp-buffer
        (set-buffer-multibyte nil)
        (insert empty-state)
        (let ((coding-system-for-write 'no-conversion))
          (write-region (point-min) (point-max) path nil 'silent)))
      (list 200 (list :id_slot id :filename filename :n_saved 0 :n_written 36
                      :timings (list :save_ms 0.0)) nil))
     ((equal action "restore")
      (if (and (file-readable-p path)
               (= (nth 7 (file-attributes path)) 36))
          (list 200 (list :id_slot id :filename filename :n_restored 0 :n_read 36
                          :timings (list :restore_ms 0.0)) nil)
        (list 400 (list :error (list :code 400
                                     :message (concat "Unable to restore slot: "
                                                      "No available space in KV cache or "
                                                      "invalid slot save file")
                                     :type "invalid_request_error")) nil)))
     ((equal action "erase")
      (list 200 (list :id_slot id :n_erased 0) nil)))))

(defun nl-llm-server-test-backend (&optional created props simulate-model-latency)
  "Return a deterministic backend suitable for protocol tests.
When SIMULATE-MODEL-LATENCY is non-nil, model an output without an end token
for unbounded requests and add per-token latency for large finite budgets."
  (let* ((created (or created (floor (float-time))))
         (lora-adapters [])
         (generate
          (lambda (_prompt params callback)
            (let* ((schema (plist-get params :json_schema))
                   (requested (plist-get params :n_predict))
                   (limit (or requested 128))
                   (ids (cond ((<= limit 0) nil)
                              ((= limit 1) '(111))
                              (t '(111 107)))))
              ;; The tiny b13726 test model's first token for an empty schema
              ;; is 6, which violates the object grammar b13726 builds from
              ;; that schema. Keep this backend failure distinct from schema
              ;; validation, which accepts an empty schema.
              (when (or (eq schema t)
                        (equal schema '(:json-object t)))
                (error (concat "got exception: Unexpected empty grammar stack "
                               "after accepting piece: 6 (6)")))
              (dolist (id ids) (funcall callback id (string id) nil))
              (list :stop-reason (if (and requested (>= (length ids) requested))
                                     "limit" "stop")
                    :prompt-n 0 :predicted-n (length ids)
                    :prompt-ms 0.0 :predicted-ms 0.0))))
         (backend
          (list :model-info (lambda () (list :id "test-model" :created created
                                             :vocab_type 7 :n_vocab 8 :n_ctx 128
                                             :n_ctx_train 128 :n_embd 16 :n_params 2864
                                             :size 11456 :ftype "(guessed) all F32" :n-slots 4))
                :tokenize (lambda (text &optional _special) (nl-llm-server-test--tokenize text))
                :detokenize (lambda (ids) (mapconcat #'number-to-string ids ""))
                :render (lambda (messages)
                          (concat
                           (mapconcat (lambda (message)
                                        (format "<|im_start|>%s\n%s<|im_end|>\n"
                                                (or (plist-get message :role) "user")
                                                (nl-llm-server--content-text
                                                 (plist-get message :content))))
                                      messages "")
                           "<|im_start|>assistant\n"))
                :generate generate
                :rerank #'nl-llm-server--test-rerank
                :embed (lambda (text) (vector (/ (float (length text)) 100.0) 0.0))
                :slot-action #'nl-llm-server-test--slot-action
                :slot-list
                (lambda ()
                  (vconcat
                   (cl-loop for id below 4
                            collect (list :id id :n_ctx 128 :speculative :json-false
                                          :is_processing :json-false))))
                :lora-get (lambda () lora-adapters)
                :lora-set (lambda (_entries) (list :success t))
                :props (and props (lambda () props)))))
    (when simulate-model-latency
      (setq backend
            (plist-put
             backend :generate-start
             (lambda (prompt params callback)
               (vector prompt params callback nil nil (float-time))))
            backend
            (plist-put
             backend :generate-poll
             (lambda (job)
               (let* ((params (aref job 1))
                      (requested (plist-get params :n_predict))
                      (unbounded (or (null requested)
                                     (and (numberp requested) (< requested 0))))
                      (estimated-tokens
                       (if unbounded 127
                         (if (> requested 2) (max 0 (min requested 127)) 0)))
                      (stops (nl-llm-server--stop-sequences params)))
                 (if (and (not (cl-some (lambda (stop) (string-match-p
                                                        (regexp-quote stop) "ok"))
                                       stops))
                          (and (aref job 0)
                               (> estimated-tokens 0)
                               (< (- (float-time) (aref job 5))
                                  (* 0.005 estimated-tokens))))
                     nil
                   (unless (aref job 3)
                     (aset job 3
                           (funcall generate (aref job 0) params (aref job 2))))
                   (aref job 3)))))
            backend
            (plist-put backend :generate-cancel
                       (lambda (job) (aset job 4 t)))))
    backend))

(defun nl-llm-server-test-router-backend (&optional created)
  "Return a deterministic backend with one unloadable model preset."
  (let ((backend (nl-llm-server-test-backend created))
        (loaded nil))
    (setq backend
          (plist-put
           backend :router-model-list
           (lambda (_query)
             (list :object "list"
                   :data (vector (list :id "test-model" :object "model"
                                       :status (list :value
                                                     (if loaded "loaded" "unloaded"))))))))
    (setq backend
          (plist-put
           backend :router-load
           (lambda (body)
             (let ((name (plist-get body :model)))
               (cond
                ((not (equal name "test-model"))
                 (list 404 (cdr (nl-llm-server--error
                                 404 "File Not Found" 404 "not_found_error")) nil))
                (loaded
                 (list 400 (cdr (nl-llm-server--error
                                 400 "model is already running" 400
                                 "invalid_request_error")) nil))
                (t (setq loaded t) (list 200 (list :success t) nil)))))))
    (setq backend
          (plist-put
           backend :router-unload
           (lambda (body _query)
             (let ((name (plist-get body :model)))
               (cond
                ((not (equal name "test-model"))
                 (list 400 (cdr (nl-llm-server--error
                                 400 "model is not found" 400
                                 "invalid_request_error")) nil))
                ((not loaded)
                 (list 400 (cdr (nl-llm-server--error
                                 400 "model is not running" 400
                                 "invalid_request_error")) nil))
                (t (setq loaded nil) (list 200 (list :success t) nil)))))))
    backend))

(defun nl-llm-server--json-encode-normalize (value)
  "Replace the explicit JSON null marker in VALUE with an encoder null."
  (cond
   ((eq value :json-null) nil)
   ((and (consp value) (keywordp (car value)))
    (let ((tail value) result)
      (while tail
        (push (car tail) result)
        (push (nl-llm-server--json-encode-normalize (cadr tail)) result)
        (setq tail (cddr tail)))
      (nreverse result)))
   ;; Emacs treats a list whose members look like key/value pairs as an
   ;; alist when encoding it.  JSON arrays can have arbitrary nested values,
   ;; so make their array shape explicit before reaching `json-encode'.
   ((consp value)
    (vconcat (mapcar #'nl-llm-server--json-encode-normalize value)))
   ((vectorp value)
    (vconcat (mapcar #'nl-llm-server--json-encode-normalize (append value nil))))
   (t value)))

(defun nl-llm-server--json (object)
  "Encode OBJECT as JSON, preserving explicit JSON null markers."
  (json-encode (nl-llm-server--json-encode-normalize object)))

(defun nl-llm-server--json-dump (value)
  "Serialize normalized JSON VALUE compactly with b13726 object-key order."
  (cond
   ((eq value :json-null) "null")
   ((eq value :json-false) "false")
   ((eq value t) "true")
   ((stringp value) (json-encode value))
   ((numberp value) (json-encode value))
   ((nl-llm-server--json-object-p value)
    (let ((tail (if (eq (car value) :json-object) (cddr value) value)) entries)
      (while tail
        (push (cons (substring (symbol-name (car tail)) 1) (cadr tail)) entries)
        (setq tail (cddr tail)))
      (concat "{"
              (mapconcat (lambda (entry)
                           (concat (json-encode (car entry)) ":"
                                   (nl-llm-server--json-dump (cdr entry))))
                         (nreverse entries) ",")
              "}")))
   ((or (null value)
        (and (consp value) (not (nl-llm-server--json-object-p value)))
        (and (vectorp value) (not (stringp value))))
    (concat "[" (mapconcat #'nl-llm-server--json-dump
                            (if (vectorp value) (append value nil) value) ",") "]"))
   (t (json-encode value))))

(defconst nl-llm-server--metric-items
  '((counter
     "prompt_tokens_total" "Number of prompt tokens processed, excluding cached tokens" :prompt-tokens)
    (counter
     "prompt_tokens_cached_total" "Number of prompt tokens reused from the cache" :prompt-cached)
    (counter "prompt_seconds_total" "Total time spent processing prompts" :prompt-seconds)
    (counter "tokens_predicted_total" "Number of generation tokens processed" :predicted-tokens)
    (counter "tokens_predicted_seconds_total" "Total time spent generating tokens" :predicted-seconds)
    (counter "n_decode_total" "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding" :n-decode)
    (counter "n_tokens_max" "Largest observed sequence length (prompt + generation)" :n-tokens-max)
    (counter "kv_preemptions_total" "Requests paused to recompute later because the KV cache was full" :zero)
    (counter "kv_preempted_tokens_total" "Tokens whose KV cells were freed by preemption and must be recomputed" :zero)
    (counter "spec_decode_num_draft_tokens_total" "Speculative: Total draft tokens generated" :zero)
    (counter "spec_decode_num_accepted_tokens_total" "Speculative: Total draft tokens accepted by the target model" :zero)
    (counter "spec_decode_num_drafts_total" "Speculative: Total speculative decoding verification steps" :zero)
    (counter "prompt_cache_disk_saves_total" "Disk prompt cache: Number of prompts saved" :zero)
    (counter "prompt_cache_disk_save_bytes_total" "Disk prompt cache: Number of bytes written" :zero)
    (counter "prompt_cache_disk_save_seconds_total" "Disk prompt cache: Total time spent saving prompts" :zero)
    (counter "prompt_cache_disk_loads_total" "Disk prompt cache: Number of prompts loaded" :zero)
    (counter "prompt_cache_disk_load_bytes_total" "Disk prompt cache: Number of bytes read" :zero)
    (counter "prompt_cache_disk_load_seconds_total" "Disk prompt cache: Total time spent loading prompts" :zero)
    (counter "prompt_cache_disk_evictions_total" "Disk prompt cache: Number of files removed to stay under the size limit" :zero)
    (gauge "prompt_tokens_seconds" "Average prompt throughput in tokens/s" :prompt-rate)
    (gauge "predicted_tokens_seconds" "Average generation throughput in tokens/s" :predicted-rate)
    (gauge "requests_processing" "Number of requests processing" :zero)
    (gauge "requests_deferred" "Number of requests deferred" :zero)
    (gauge "n_busy_slots_per_decode" "Average number of busy slots per llama_decode() call" :zero)
    (gauge "prompt_cache_disk_files" "Disk prompt cache: Number of files in the directory" :zero)
    (gauge "prompt_cache_disk_bytes" "Disk prompt cache: Size of the directory in bytes" :zero)))

(defun nl-llm-server--metrics-ensure-state ()
  "Create the counters table if it has not been initialized."
  (unless (hash-table-p nl-llm-server-metrics-state)
    (setq nl-llm-server-metrics-state (make-hash-table :test #'eq))))

(defun nl-llm-server--metrics-number (key)
  "Return metrics value for KEY as a Prometheus number."
  (let ((value (if (eq key :zero) 0
                 (gethash key nl-llm-server-metrics-state 0))))
    (if (and (numberp value) (= value (truncate value)))
        (number-to-string (truncate value))
      (format "%g" value))))

(defun nl-llm-server--metrics-text ()
  "Render the b13726 Prometheus metric names, descriptions, and values."
  (nl-llm-server--metrics-ensure-state)
  (concat
   (mapconcat
    (lambda (item)
      (let ((kind (nth 0 item)) (name (nth 1 item))
            (help (nth 2 item)) (key (nth 3 item)))
        (format "# HELP llamacpp:%s %s\n# TYPE llamacpp:%s %s\nllamacpp:%s %s\n"
                name help name kind name (nl-llm-server--metrics-number key))))
    nl-llm-server--metric-items "")
   "# HELP llamacpp:prompt_cache_disk_skips_total Disk prompt cache: Number of saves skipped by reason\n"
   "# TYPE llamacpp:prompt_cache_disk_skips_total counter\n"
   "llamacpp:prompt_cache_disk_skips_total{reason=\"lora\"} 0\n"
   "llamacpp:prompt_cache_disk_skips_total{reason=\"min_tokens\"} 0\n"
   "llamacpp:prompt_cache_disk_skips_total{reason=\"quota\"} 0\n"))

(defun nl-llm-server--stop-sequences (params)
  "Return nonempty stop strings in generation PARAMS in request order."
  (let ((value (plist-get params :stop)))
    (cond
     ((stringp value) (unless (string-empty-p value) (list value)))
     ((and (vectorp value) (not (stringp value)))
      (cl-remove-if-not (lambda (item) (and (stringp item)
                                            (not (string-empty-p item))))
                        (append value nil)))
     ((and (listp value) (not (nl-llm-server--json-object-p value)))
      (cl-remove-if-not (lambda (item) (and (stringp item)
                                            (not (string-empty-p item)))) value))
     (t nil))))

(defun nl-llm-server--stop-input-error (params &optional key)
  "Return b13726's error for a non-string member of PARAMS stop arrays.
KEY selects the field that carries the stop sequence list."
  (let ((value (plist-get params (or key :stop))))
    (when (nl-llm-server--json-array-p value)
      (let ((items (if (vectorp value) (append value nil) value))
            invalid found)
        (dolist (item items)
                     (when (and (not found)
                                (not (or (stringp item)
                                         (eq item :json-null)
                                         (and (null item)
                                              (not nl-llm-server--wire-request-p)))))
            (setq invalid item found t)))
        (when found
          (format (concat "Field 'stop': [json.exception.type_error.302] "
                          "type must be string, but is %s")
                  (nl-llm-server--json-type invalid)))))))

(defun nl-llm-server--stop-match (tail piece sequences)
  "Return the earliest stop match in PIECE following TAIL.
The result is a cons of offset in the joined text and stop string."
  (let ((joined (concat tail piece))
        (tail-length (length tail))
        (best-position nil)
        (best-sequence nil))
    (dolist (sequence sequences)
      (let ((position (string-match (regexp-quote sequence) joined)))
        (while (and position
                    (<= (+ position (length sequence)) tail-length))
          (setq position
                (string-match (regexp-quote sequence) joined (1+ position))))
        (when (and position (or (null best-position) (< position best-position)))
          (setq best-position position
                best-sequence sequence))))
    (and best-position (cons best-position best-sequence))))

(defun nl-llm-server--slot-state (backend)
  "Return BACKEND's FIFO slot state, creating it when needed."
  (or (gethash backend nl-llm-server--slot-queues)
      (let* ((info (funcall (plist-get backend :model-info)))
             (capacity (or (plist-get info :n-slots) 1))
             (state (list :capacity (max 1 capacity) :active 0 :waiters nil)))
        (puthash backend state nl-llm-server--slot-queues)
        state)))

(defun nl-llm-server--slot-enqueue (backend)
  "Return a slot ticket for BACKEND, granting immediately or appending FIFO."
  (let* ((state (nl-llm-server--slot-state backend))
         (ticket (vector :queued backend nl-llm-server--active-process))
         (waiters (plist-get state :waiters)))
    (if (and (null waiters) (< (plist-get state :active)
                               (plist-get state :capacity)))
        (progn
          (aset ticket 0 :active)
          (plist-put state :active (1+ (plist-get state :active))))
      (plist-put state :waiters (append waiters (list ticket))))
    (puthash backend state nl-llm-server--slot-queues)
    ticket))

(defun nl-llm-server--slot-cancel (ticket)
  "Cancel queued TICKET or release it if already active."
  (when (and (vectorp ticket) (> (length ticket) 1))
    (pcase (aref ticket 0)
      (:queued
       (let* ((backend (aref ticket 1))
              (state (gethash backend nl-llm-server--slot-queues)))
         (plist-put state :waiters (delq ticket (plist-get state :waiters)))
         (aset ticket 0 :cancelled)
         (puthash backend state nl-llm-server--slot-queues)))
      (:active (nl-llm-server--slot-release ticket))))
  nil)

(defun nl-llm-server--slot-acquire (backend)
  "Acquire one FIFO slot for BACKEND, returning its ticket or nil on cancel."
  (let* ((process nl-llm-server--active-process)
         (pending (and process (process-get process 'nl-llm-slot-ticket)))
         (ticket (if (and (vectorp pending) (> (length pending) 1)
                          (eq (aref pending 1) backend)
                          (eq (aref pending 0) :active))
                     (progn (process-put process 'nl-llm-slot-ticket nil) pending)
                   (nl-llm-server--slot-enqueue backend))))
    (when (and process (process-live-p process)
               (eq (aref ticket 0) :queued))
      (throw 'nl-llm-server-defer-generation (list :deferred ticket)))
    (while (eq (aref ticket 0) :queued)
      (nl-llm-server--generation-pump)
      (when (and (eq (aref ticket 0) :queued)
                 nl-llm-server--active-process
                 (not (process-live-p nl-llm-server--active-process))
                 (not nl-llm-server--active-stream-id))
        (nl-llm-server--slot-cancel ticket))
      (when (eq (aref ticket 0) :queued)
        (accept-process-output nil 0.01)))
    (if (eq (aref ticket 0) :active)
        (if (and nl-llm-server--active-process
                 (not (process-live-p nl-llm-server--active-process))
                 (not nl-llm-server--active-stream-id))
            (progn
              (nl-llm-server--slot-release ticket)
              nil)
          ticket)
      nil)))

(defun nl-llm-server--slot-release (ticket)
  "Release active slot TICKET and grant it to the oldest waiting request."
  (when (and (vectorp ticket) (eq (aref ticket 0) :active))
    (let* ((backend (aref ticket 1))
           (state (gethash backend nl-llm-server--slot-queues))
           (waiters (plist-get state :waiters))
           (next (car waiters)))
      (aset ticket 0 :released)
      (if next
          (progn
            (aset next 0 :active)
            (plist-put state :waiters (cdr waiters))
            (when (aref next 2)
              (run-at-time 0 nil #'nl-llm-server--resume-slot-ticket next)))
        (plist-put state :active (max 0 (1- (plist-get state :active)))))
      (puthash backend state nl-llm-server--slot-queues))))

(defun nl-llm-server--resume-slot-ticket (ticket)
  "Resume the HTTP request waiting on granted TICKET."
  (let ((process (aref ticket 2)))
    (if (not (and process (process-live-p process)))
        (nl-llm-server--slot-release ticket)
      (process-put process 'nl-llm-slot-ticket ticket)
      (nl-llm-server--filter process ""))))

(defun nl-llm-server--generation-pump ()
  "Advance active jobs in request order and release slots on completion."
  (dolist (state (copy-sequence nl-llm-server--generation-jobs))
    (unless (aref state 9)
      (let ((conversation-id (aref state 5))
            (process (aref state 4))
            (cancel (aref state 8)))
        (cond
         ((aref state 1)
          (aset state 2 (list :stop-reason "cancelled" :predicted-n 0
                             :prompt-ms 0.0 :predicted-ms 0.0))
          (aset state 9 t))
         ((and process (not conversation-id) (not (process-live-p process)))
          (aset state 1 t)
          (when cancel (funcall cancel (aref state 0)))
          (aset state 2 (list :stop-reason "cancelled" :predicted-n 0
                             :prompt-ms 0.0 :predicted-ms 0.0))
          (aset state 9 t))
         (t
          (let ((result (funcall (aref state 7) (aref state 0))))
            (when result
              (aset state 2 result)
              (aset state 9 t)))))
        (when (aref state 9)
          (nl-llm-server--slot-release (aref state 3))
          (aset state 3 nil))))))

(defun nl-llm-server--backend-generate (ids params callback)
  "Run generation with async backend hooks when the backend provides them."
  (let ((slot (nl-llm-server--slot-acquire nl-llm-server-backend)))
    (if (null slot)
        (list :stop-reason "cancelled" :predicted-n 0
              :prompt-ms 0.0 :predicted-ms 0.0)
      (unwind-protect
          (let ((start (plist-get nl-llm-server-backend :generate-start))
                (poll (plist-get nl-llm-server-backend :generate-poll))
                (cancel (plist-get nl-llm-server-backend :generate-cancel)))
            (if (and start poll)
                (let* ((job (funcall start ids params callback))
                       (state (vector job nil nil slot
                                      nl-llm-server--active-process
                                      nl-llm-server--active-stream-id
                                      nl-llm-server-backend poll cancel nil))
                       (conversation-id nl-llm-server--active-stream-id))
                  (push state nl-llm-server--generation-jobs)
                  (when conversation-id
                    (remhash conversation-id nl-llm-server-stream-cancelled)
                    (puthash conversation-id state nl-llm-server-stream-jobs)
                    (unless (gethash conversation-id nl-llm-server-stream-sessions)
                      (puthash conversation-id
                               (list :data "" :dropped-prefix 0 :total-bytes 0
                                     :started-at (floor (float-time)) :completed-at nil)
                               nl-llm-server-stream-sessions)))
                  (unwind-protect
                      (progn
                        (while (not (aref state 9))
                          (nl-llm-server--generation-pump)
                          (unless (aref state 9)
                            (accept-process-output nil 0.01)))
                        (aref state 2))
                    (unless (aref state 9)
                      (aset state 1 t)
                      (when cancel (funcall cancel job))
                      (nl-llm-server--slot-release (aref state 3)))
                    (setq nl-llm-server--generation-jobs
                          (delq state nl-llm-server--generation-jobs))
                    (when (and conversation-id
                               (eq (gethash conversation-id
                                            nl-llm-server-stream-jobs) state))
                      (remhash conversation-id nl-llm-server-stream-jobs))))
              (funcall (plist-get nl-llm-server-backend :generate)
                       ids params callback)))
        (nl-llm-server--slot-release slot)))))

(defun nl-llm-server--generate (ids params callback)
  "Call the backend generator, apply stop strings, and update metrics for IDS."
  (nl-llm-server--metrics-ensure-state)
  (unless (hash-table-p nl-llm-server-prompt-cache)
    (setq nl-llm-server-prompt-cache (make-hash-table :test #'equal)))
  (let ((generated 0)
        (cache-n (or (gethash ids nl-llm-server-prompt-cache) 0))
        (sequences (nl-llm-server--stop-sequences params))
        (captured nil)
        (tail "")
        (max-stop-length 0)
        (text-length 0)
        (matched-stop nil)
        result)
    (dolist (sequence sequences)
      (setq max-stop-length (max max-stop-length (length sequence))))
    (setq result
          (nl-llm-server--backend-generate ids params
                   (lambda (id piece probabilities)
                     (unless matched-stop
                       (if (null sequences)
                           (progn
                             (cl-incf generated)
                             (funcall callback id piece probabilities))
                         (let ((match (nl-llm-server--stop-match
                                       tail piece sequences)))
                           (push (list id piece probabilities text-length) captured)
                           (setq text-length (+ text-length (length piece)))
                           (if match
                               (setq matched-stop
                                     (list (+ (- text-length (length piece)
                                                (length tail))
                                              (car match))
                                           (cdr match)
                                           text-length))
                             (setq tail
                                   (if (> max-stop-length 1)
                                       (let ((joined (concat tail piece)))
                                         (substring joined
                                                    (max 0 (- (length joined)
                                                              (1- max-stop-length)))))
                                     "")))))))))
    (when matched-stop
      (let ((stop-position (nth 0 matched-stop))
            (stop-sequence (nth 1 matched-stop))
            (stop-end (+ (nth 0 matched-stop) (length (nth 1 matched-stop))))
            (offset 0))
        (dolist (entry (nreverse captured))
          (let* ((piece (nth 1 entry))
                 (end (+ offset (length piece))))
            (when (< offset stop-end)
              (cl-incf generated)
              (funcall callback (car entry)
                       (if (<= stop-position offset) ""
                         (substring piece 0 (min (length piece)
                                                 (- stop-position offset))))
                       (nth 2 entry)))
            (setq offset end)))
        (setq result (plist-put result :stop-reason "word")
              result (plist-put result :stop-sequence stop-sequence))))
    (unless matched-stop
      (dolist (entry (nreverse captured))
        (cl-incf generated)
        (funcall callback (car entry) (nth 1 entry) (nth 2 entry))))
    (setq result (plist-put result :predicted-n generated))
    (setq result (plist-put result :cache-n cache-n))
    (unless (gethash ids nl-llm-server-prompt-cache)
      (let ((key (copy-sequence ids)))
        (puthash key (length ids) nl-llm-server-prompt-cache)
        (push key nl-llm-server-prompt-cache-order)
        (when (> (length nl-llm-server-prompt-cache-order) 1024)
          (let ((oldest (car (last nl-llm-server-prompt-cache-order))))
            (remhash oldest nl-llm-server-prompt-cache)
            (setq nl-llm-server-prompt-cache-order
                  (butlast nl-llm-server-prompt-cache-order))))))
    (let* ((prompt-n (- (length ids) cache-n))
           (predicted-n generated)
           (prompt-ms (or (plist-get result :prompt-ms) 0.0))
           (predicted-ms (or (plist-get result :predicted-ms) 0.0))
           (state nl-llm-server-metrics-state)
           (total-n (+ prompt-n predicted-n)))
      (puthash :prompt-tokens (+ (gethash :prompt-tokens state 0) prompt-n) state)
      (puthash :prompt-cached (+ (gethash :prompt-cached state 0) cache-n) state)
      (puthash :predicted-tokens (+ (gethash :predicted-tokens state 0) predicted-n) state)
      (puthash :prompt-seconds (+ (gethash :prompt-seconds state 0.0) (/ prompt-ms 1000.0)) state)
      (puthash :predicted-seconds (+ (gethash :predicted-seconds state 0.0)
                                     (/ predicted-ms 1000.0)) state)
      (puthash :n-decode (+ (gethash :n-decode state 0) (max 0 (1- predicted-n))) state)
      (puthash :n-tokens-max (max (gethash :n-tokens-max state 0) total-n) state)
      (puthash :prompt-rate 0.0 state)
      (puthash :predicted-rate 0.0 state))
    result))

(defun nl-llm-server--get (key object &optional default)
  "Get KEY from plist OBJECT or DEFAULT."
  (if (plist-member object key) (plist-get object key) default))

(defun nl-llm-server--error (status message &optional code type)
  "Build a llama style error response."
  (cons status (list :error (list :message message :type (or type "invalid_request_error")
                                 :code code))))

(defun nl-llm-server--json-type (value)
  "Return the JSON type name of VALUE as parsed by the server."
  (cond ((eq value :json-null) "null")
        ((eq value :json-false) "boolean")
        ((nl-llm-server--json-object-p value) "object")
        ((stringp value) "string")
        ((numberp value) "number")
        ((or (null value) (listp value) (vectorp value)) "array")
        ((eq value t) "boolean")
        (t "object")))

(defun nl-llm-server--type-error (expected value)
  "Build a 400 response saying VALUE must be JSON type EXPECTED."
  (list 400
        (list :error
              (list :code 400
                    :message (format "[json.exception.type_error.302] type must be %s, but is %s"
                                     expected (nl-llm-server--json-type value))
                    :type "invalid_request_error")) nil))

(defun nl-llm-server--responses-item-error (item)
  "Return the b13726 validation error for Responses input ITEM, or nil."
  (let ((role (plist-get item :role))
        (type (plist-get item :type))
        (content (plist-get item :content)))
    (cond
     ((stringp content) nil)
     ((and (member role '("user" "system" "developer"))
           (listp content) (not (nl-llm-server--json-object-p content)))
      (catch 'invalid
        (dolist (part content)
          (let ((part-type (plist-get part :type)))
            (cond
             ((and (equal part-type "input_text")
                   (not (plist-member part :text)))
              (throw 'invalid "'Input text' requires 'text'"))
             ((and (equal part-type "input_image")
                   (not (plist-member part :image_url)))
              (throw 'invalid "'image_url' is required"))
             ((equal part-type "input_file")
              (throw 'invalid "'input_file' is not supported")))))
        nil))
     ((and (equal role "assistant") (equal type "message")
           (listp content) (not (nl-llm-server--json-object-p content)))
      (catch 'invalid
        (dolist (part content)
          (let ((part-type (plist-get part :type)))
            (cond
             ((member part-type '("output_text" "input_text"))
              (unless (stringp (plist-get part :text))
                (throw 'invalid "'Output text' requires 'text'")))
             ((equal part-type "refusal")
              (unless (stringp (plist-get part :refusal))
                (throw 'invalid "'Refusal' requires 'refusal'")))
             (t (throw 'invalid "'type' must be one of 'output_text' or 'refusal'")))))
        nil))
     ((and (equal type "function_call")
           (cl-every #'stringp (list (plist-get item :arguments)
                                    (plist-get item :call_id)
                                    (plist-get item :name)))) nil)
     ((and (equal type "function_call_output")
           (stringp (plist-get item :call_id))
           (or (stringp (plist-get item :output))
               (and (listp (plist-get item :output))
                    (not (nl-llm-server--json-object-p
                          (plist-get item :output)))))) nil)
     (t "Cannot determine type of 'item'"))))

(defun nl-llm-server--responses-messages (input)
  "Convert Responses INPUT items into backend render messages."
  (if (stringp input)
      (list (list :role "user" :content input))
    (let (messages)
      (dolist (item input)
        (when (or (plist-member item :content)
                  (equal (plist-get item :type) "function_call_output"))
          (push (if (equal (plist-get item :type) "function_call_output")
                    (list :role "tool" :content (plist-get item :output))
                  (list :role (or (plist-get item :role) "user")
                        :content (plist-get item :content)))
                messages)))
      (nreverse messages))))

(defun nl-llm-server--input-token-count (messages)
  "Return the rendered token count for chat MESSAGES using backend hooks."
  (let* ((prompt (funcall (plist-get nl-llm-server-backend :render) messages))
         (tokens (funcall (plist-get nl-llm-server-backend :tokenize) prompt)))
    (length tokens)))

(defun nl-llm-server--embedding-subprompt-valid-p (prompt)
  "Return non-nil when PROMPT matches b13726's input subprompt shapes."
  (cond
   ((stringp prompt) t)
   ((nl-llm-server--json-object-p prompt)
    (and (plist-member prompt :prompt_string)
         (nl-llm-server--embedding-subprompt-valid-p
          (plist-get prompt :prompt_string))))
   ((listp prompt)
    (if (cl-some #'numberp prompt)
        (cl-every (lambda (item) (or (numberp item) (stringp item))) prompt)
      (cl-every #'nl-llm-server--embedding-subprompt-valid-p prompt)))
   (t nil)))

(defun nl-llm-server--embedding-input-valid-p (input)
  "Return non-nil when INPUT has a supported top-level embedding shape."
  (nl-llm-server--embedding-subprompt-valid-p input))

(defun nl-llm-server--embedding-text (prompt)
  "Convert a validated embedding PROMPT into backend text."
  (cond
   ((stringp prompt) prompt)
   ((nl-llm-server--json-object-p prompt)
    (cond ((plist-member prompt :prompt_string)
           (nl-llm-server--embedding-text (plist-get prompt :prompt_string)))
          ((stringp (plist-get prompt :content)) (plist-get prompt :content))
          ((listp (plist-get prompt :content))
           (mapconcat (lambda (part) (or (plist-get part :text) ""))
                      (plist-get prompt :content) ""))
          (t "")))
   ((listp prompt)
    (if (cl-some #'numberp prompt)
        (mapconcat (lambda (part)
                     (if (numberp part)
                         (funcall (plist-get nl-llm-server-backend :detokenize)
                                  (list (nl-llm-server--token-id part)))
                       part)) prompt "")
      (mapconcat #'nl-llm-server--embedding-text prompt "")))
   (t "")))

(defun nl-llm-server--embedding-items (input)
  "Return one or more backend prompts represented by INPUT."
  (if (and (listp input) (not (nl-llm-server--json-object-p input))
           (not (cl-some #'numberp input)))
      input
    (list input)))

(defun nl-llm-server--float32-bits (number)
  "Return the IEEE-754 single precision bit pattern for NUMBER."
  (let* ((negative (< number 0))
         (value (abs (float number)))
         (sign (if negative #x80000000 0))
         exponent mantissa)
    (if (= value 0.0)
        sign
      (if (< value (expt 2.0 -126))
          (setq exponent 0 mantissa (round (* value (expt 2.0 149))))
        (setq exponent (+ 127 (floor (/ (log value) (log 2.0))))
              mantissa (round (* (1- (/ value (expt 2.0 (- exponent 127))))
                                 (expt 2 23)))
              exponent (if (= mantissa (expt 2 23)) (1+ exponent) exponent)
              mantissa (if (= mantissa (expt 2 23)) 0 mantissa)))
      (logior sign (ash exponent 23) mantissa))))

(defun nl-llm-server--embedding-base64 (embedding)
  "Encode numeric EMBEDDING values as little-endian float32 base64."
  (let* ((values (if (vectorp embedding) (append embedding nil) embedding))
         (bytes (encode-coding-string
                 (make-string (* 4 (length values)) 0) 'binary t))
         (offset 0))
    (dolist (value values)
      (let ((bits (nl-llm-server--float32-bits value)))
        (dotimes (byte 4)
          (aset bytes (+ offset byte) (logand (ash bits (* -8 byte)) #xff)))
        (setq offset (+ offset 4))))
    (base64-encode-string bytes t)))

(defun nl-llm-server--rerank-item-error (item)
  "Return b13726's validation message for one rerank ITEM, or nil."
  (if (stringp item)
      nil
    (if (not (nl-llm-server--json-object-p item))
        "rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}"
      (cond
       ((or (plist-member item :video) (plist-member item :fps)
            (plist-member item :max_frames))
        "video/fps/max_frames are not supported for rerank input")
       ((let ((text (plist-get item :text)))
          (and (not (memq text '(nil :null :json-null)))
               (not (stringp text))
               (not (and (nl-llm-server--json-array-p text)
                         (cl-every #'stringp
                                   (if (vectorp text) (append text nil) text))))))
        (let ((text (plist-get item :text)))
          (if (nl-llm-server--json-array-p text)
              "\"text\" array elements must be strings"
            "\"text\" must be a string or an array of strings")))
       ((let ((image (plist-get item :image)))
          (and (not (memq image '(nil :null :json-null)))
               (not (stringp image))
               (not (and (nl-llm-server--json-array-p image)
                         (cl-every #'stringp
                                   (if (vectorp image) (append image nil) image))))))
        (let ((image (plist-get item :image)))
          (if (nl-llm-server--json-array-p image)
              "\"image\" array elements must be strings"
            "\"image\" must be a string or an array of strings")))
       ((stringp (plist-get item :image))
        (nl-llm-server--rerank-media-error (plist-get item :image)))
       ((nl-llm-server--json-array-p (plist-get item :image))
        (cl-loop for image in (let ((value (plist-get item :image)))
                               (if (vectorp value) (append value nil) value))
                 thereis (nl-llm-server--rerank-media-error image)))))))

(defun nl-llm-server--rerank-media-error (value)
  "Return b13726's local validation error for rerank media VALUE."
  (cond
   ((string-prefix-p "http" value) nil)
   ((string-prefix-p "file://" value)
    "file:// URLs are not allowed unless --media-path is specified")
   ((string-prefix-p "data:" value)
    (let* ((comma-count (cl-count ?, value))
           (header (car (split-string value "," nil))))
      (cond
       ((/= comma-count 1) "Invalid uri-encoded base64 value")
       ((not (or (string-prefix-p "data:image/" header)
                 (string-prefix-p "data:video/" header)
                 (string-prefix-p "data:audio/" header)))
        (concat "Invalid uri format: " header))
       ((not (string-suffix-p "base64" header)) "uri must be base64 encoded")
       (t nil))))
   ((condition-case nil
        (string-empty-p (base64-decode-string value))
      (error t))
    "Invalid base64 value")
   (t nil)))

(defun nl-llm-server--rerank-top-n (value document-count)
  "Return b13726's integer `top_n' value or DOCUMENT-COUNT fallback."
  (cond
   ((eq value t) 1)
   ((eq value :json-false) 0)
   ((integerp value)
    (if (<= -9223372036854775808 value 18446744073709551615)
        (let ((wrapped (logand value #xffffffff)))
          (if (>= wrapped #x80000000) (- wrapped #x100000000) wrapped))
      -2147483648))
   ((floatp value)
    (let ((converted (truncate value)))
      (if (<= -2147483648 converted 2147483647)
          converted
        -2147483648)))
   (t document-count)))

(defun nl-llm-server--json-int32 (value)
  "Convert JSON numeric VALUE like nlohmann's `get<int32_t>'."
  (cond
   ((eq value t) 1)
   ((eq value :json-false) 0)
   ((integerp value)
    (if (<= -9223372036854775808 value 18446744073709551615)
        (let ((wrapped (logand value #xffffffff)))
          (if (>= wrapped #x80000000) (- wrapped #x100000000) wrapped))
      -2147483648))
   ((floatp value)
    (let ((converted (truncate value)))
      (if (<= -2147483648 converted 2147483647) converted -2147483648)))
   (t (signal 'wrong-type-argument (list 'numberp value)))))

(defun nl-llm-server--json-int32-or-default (value default)
  "Convert JSON number VALUE to int32, or return DEFAULT for other types."
  (if (or (numberp value) (memq value '(t :json-false)))
      (nl-llm-server--json-int32 value)
    default))

(defun nl-llm-server--choice-count (body)
  "Return the validated OpenAI choice count from BODY."
  (let ((value (plist-get body :n)))
    (if (or (not (plist-member body :n)) (eq value :json-null))
        1
      (nl-llm-server--json-int32 value))))

(defun nl-llm-server--n-predict-field (body)
  "Return the first non-null n_predict schema field from BODY."
  (catch 'found
    (dolist (key '(:n_predict :max_completion_tokens :max_tokens))
      (when (and (plist-member body key)
                 (not (eq (plist-get body key) :json-null)))
        (throw 'found (cons key (plist-get body key)))))))

(defun nl-llm-server--n-predict-parameters (body)
  "Copy BODY with its selected n_predict schema field converted."
  (let ((field (nl-llm-server--n-predict-field body))
        (params (copy-sequence body)))
    (if field
        (plist-put params :n_predict (nl-llm-server--json-int32 (cdr field)))
      (if (eq (plist-get params :n_predict) :json-null)
          (plist-put params :n_predict nil)
        params))))

(defun nl-llm-server--n-predict-schema-error (body)
  "Return a reference-style validation response for BODY's n_predict field."
  (let ((field (nl-llm-server--n-predict-field body)))
    (when field
      (let* ((key (substring (symbol-name (car field)) 1))
             (value (cdr field))
             (prefix (concat "Field '" key "': ")))
        (cond
         ((not (or (numberp value) (memq value '(t :json-false))))
          (list 400
                (list :error
                      (list :code 400
                            :message
                            (concat prefix
                                    "[json.exception.type_error.302] "
                                    "type must be number, but is "
                                    (nl-llm-server--json-type value))
                            :type "invalid_request_error")) nil))
         (t
          (let ((converted (nl-llm-server--json-int32 value)))
            (when (or (< converted -1) (> converted 2147483647))
              (list 400
                    (list :error
                          (list :code 400
                                :message
                                (format (concat prefix
                                                "Value must be between -1 <= "
                                                "value <= 2147483647, but got %s")
                                        converted)
                                :type "invalid_request_error")) nil)))))))))

(defun nl-llm-server--n-probs-field (body)
  "Return the first non-null n_probs schema field from BODY."
  (catch 'found
    (dolist (key '(:n_probs :logprobs))
      (when (and (plist-member body key)
                 (not (eq (plist-get body key) :json-null)))
        (throw 'found (cons key (plist-get body key)))))))

(defun nl-llm-server--n-probs-parameters (body)
  "Copy BODY with its selected n_probs schema field converted."
  (let ((field (nl-llm-server--n-probs-field body))
        (params (copy-sequence body)))
    (if field
        (plist-put params :n_probs (nl-llm-server--json-int32 (cdr field)))
      (if (eq (plist-get params :n_probs) :json-null)
          (plist-put params :n_probs nil)
        params))))

(defun nl-llm-server--n-probs-schema-error (body)
  "Return a reference-style validation response for BODY's n_probs field."
  (let ((field (nl-llm-server--n-probs-field body)))
    (when (and field (not (or (numberp (cdr field))
                              (memq (cdr field) '(t :json-false)))))
      (list 400
            (list :error
                  (list :code 400
                        :message
                        (concat "Field '"
                                (substring (symbol-name (car field)) 1)
                                "': [json.exception.type_error.302] "
                                "type must be number, but is "
                                (nl-llm-server--json-type (cdr field)))
                        :type "invalid_request_error")) nil))))

(defun nl-llm-server--completion-parameters (body path)
  "Return normalized generation parameters for BODY and completion PATH."
  (let ((params (nl-llm-server--n-predict-parameters body)))
    (when (and (member path '("/completion" "/v1/completions"))
               (plist-member body :json_schema))
      (setq params (plist-put params :json_schema
                              (plist-get body :json_schema))))
    (if (equal path "/v1/chat/completions")
        (plist-put params :n_probs (nl-llm-server--chat-n-probs body))
      (nl-llm-server--n-probs-parameters params))))

(defun nl-llm-server--chat-n-probs (body)
  "Return b13726's chat n_probs conversion for BODY."
  (let ((logprobs (plist-get body :logprobs))
        (direct (nl-llm-server--n-probs-field body)))
    (cond
     ((eq logprobs t)
      (nl-llm-server--json-int32-or-default
       (plist-get body :top_logprobs) 20))
     ((and direct (eq (car direct) :n_probs))
      (nl-llm-server--json-int32 (cdr direct)))
     ((numberp logprobs) (nl-llm-server--json-int32 logprobs))
     (t 0))))

(defun nl-llm-server--rerank-documents (body)
  "Return the selected documents value from rerank BODY.
JSON null in `documents' falls back to `texts', matching b13726 `json_value'."
  (let ((documents (plist-get body :documents))
        (texts (plist-get body :texts)))
    (cond
     ((and (plist-member body :documents) (not (eq documents :json-null)))
      documents)
     ((and (plist-member body :texts) (not (eq texts :json-null))) texts)
     (t []))))

(defun nl-llm-server--rerank-input-error (body)
  "Return a b13726-compatible HTTP error route for invalid rerank BODY."
  (let* ((documents (nl-llm-server--rerank-documents body))
         (items (if (vectorp documents) (append documents nil) documents))
         (message
          (cond
           ((not (plist-member body :query)) "\"query\" must be provided")
           ((nl-llm-server--rerank-item-error (plist-get body :query)))
           ((or (not (nl-llm-server--json-array-p documents)) (null items))
            "\"documents\" must be a non-empty array of strings or objects")
           ((cl-some #'nl-llm-server--rerank-item-error items)
            (cl-some #'nl-llm-server--rerank-item-error items))
           ((< (nl-llm-server--rerank-top-n
                (plist-get body :top_n) (length items)) 0)
            "\"top_n\" must be >= 0"))))
    (when message
      (list 400 (cdr (nl-llm-server--error
                      400 message 400 "invalid_request_error")) nil))))

(defun nl-llm-server--rerank-item-text (item)
  "Return the parsed text component from rerank ITEM."
  (cond
   ((stringp item) item)
   ((and (listp item) (plist-member item :text))
    (let ((value (plist-get item :text)))
      (cond ((stringp value) value)
            ((and (listp value) (cl-every #'stringp value))
             (mapconcat #'identity value ""))
            (t ""))))
   (t "")))

(defun nl-llm-server--test-rerank-words (text)
  "Return distinct lowercase words in TEXT in their original order."
  (let ((seen (make-hash-table :test #'equal))
        (words nil))
    (dolist (word (split-string (downcase text) "[^[:alnum:]]+" t))
      (unless (gethash word seen)
        (puthash word t seen)
        (push word words)))
    (nreverse words)))

(defun nl-llm-server--test-rerank (body)
  "Return deterministic lexical ranks for the protocol test backend BODY."
  (let* ((documents (nl-llm-server--rerank-documents body))
         (items (if (vectorp documents) (append documents nil) documents))
         (query-words (nl-llm-server--test-rerank-words
                       (nl-llm-server--rerank-item-text
                        (plist-get body :query))))
         (query-set (make-hash-table :test #'equal)))
    (dolist (word query-words) (puthash word t query-set))
    (cl-loop for item in items
             for index from 0
             for words = (nl-llm-server--test-rerank-words
                          (nl-llm-server--rerank-item-text item))
             for overlap = (cl-loop for word in words
                                    count (gethash word query-set))
             collect (list :index index
                           :score (if query-words
                                      (/ (float overlap) (length query-words))
                                    0.0)
                           :tokens_evaluated (+ (length words)
                                                (length query-words))))))

(defun nl-llm-server--rerank-format-response (body model-name ranks documents)
  "Format raw rerank RANKS for BODY, using MODEL-NAME and DOCUMENTS.
RANKS is a sequence of plists with `:index', `:score', and optionally
`:tokens_evaluated', matching the server worker results."
  (let* ((tei (plist-member body :texts))
         (return-text (and tei (eq (plist-get body :return_text) t)))
         (score-key (if tei :score :relevance_score))
         (top-n (nl-llm-server--rerank-top-n
                 (plist-get body :top_n) (length documents)))
         (token-count 0)
         (elements
          (mapcar
           (lambda (rank)
             (let* ((index (if (numberp (plist-get rank :index))
                               (truncate (plist-get rank :index)) 0))
                    (score (if (numberp (plist-get rank :score))
                               (plist-get rank :score) 0.0))
                    (tokens (if (numberp (plist-get rank :tokens_evaluated))
                                (truncate (plist-get rank :tokens_evaluated)) 0)))
               (setq token-count (+ token-count tokens))
               (append (list :index index score-key score)
                       (when (and return-text (<= 0 index)
                                  (< index (length documents)))
                         (list :text (nl-llm-server--rerank-item-text
                                      (nth index documents)))))))
           ranks))
         (sorted (cl-stable-sort elements
                                 (lambda (a b)
                                   (> (plist-get a score-key)
                                      (plist-get b score-key)))))
         (limited (cl-subseq sorted 0 (min top-n (length sorted))))
         (results (vconcat limited)))
    (if tei
        results
      (list :model (if (stringp (plist-get body :model))
                       (plist-get body :model) model-name)
            :object "list"
            :usage (list :prompt_tokens token-count :total_tokens token-count)
            :results results))))

(defun nl-llm-server--responses-event (event value)
  "Format one Responses SSE EVENT carrying VALUE."
  (concat "event: " event "\ndata: " (nl-llm-server--json value) "\n\n"))

(defun nl-llm-server--responses-stream (body)
  "Return a Responses SSE stream for simple text BODY input."
  (let* ((messages (nl-llm-server--responses-messages (plist-get body :input)))
         (prompt (funcall (plist-get nl-llm-server-backend :render) messages))
         (ids (funcall (plist-get nl-llm-server-backend :tokenize) prompt))
         (params (copy-sequence body))
         (_ (when (plist-member body :max_output_tokens)
              (setq params (plist-put params :n_predict
                                      (plist-get body :max_output_tokens)))))
         (created (floor (float-time)))
         (response-id "resp-test")
         (message-id "msg-test")
         (pieces nil)
         (token-count 0)
         (delta-frames nil)
         (result
          (nl-llm-server--generate
           ids params
           (lambda (_id piece _prob)
             (push piece pieces)
             (setq token-count (1+ token-count))
             (push
              (nl-llm-server--responses-event
               "response.output_text.delta"
               (list :type "response.output_text.delta"
                     :item_id message-id :output_index 0 :content_index 0
                     :delta piece)) delta-frames))))
         (text (apply #'concat (nreverse pieces)))
         (completed (member (plist-get result :stop-reason)
                            '("stop" "word" "eos")))
         (status (if completed "completed" "incomplete"))
         (prompt-ms (or (plist-get result :prompt-ms) 0.0))
         (predicted-ms (or (plist-get result :predicted-ms) 0.0))
         (timings
          (list :cache_n (or (plist-get result :cache-n) 0)
                :prompt_n (- (length ids) (or (plist-get result :cache-n) 0))
                :prompt_ms prompt-ms
                :prompt_per_token_ms (if (> (length ids) 0)
                                         (/ prompt-ms (length ids)) 0.0)
                :prompt_per_second (if (> prompt-ms 0)
                                       (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                :predicted_n token-count :predicted_ms predicted-ms
                :predicted_per_token_ms (if (> token-count 0)
                                            (/ predicted-ms token-count) 0.0)
                :predicted_per_second (if (> predicted-ms 0)
                                          (/ (* 1000.0 token-count) predicted-ms) 0.0)))
         (created-response (list :id response-id :object "response"
                                 :status "in_progress"))
         (part (list :type "output_text" :text text :annotations [] :logprobs []))
         (item (list :type "message" :status status :id message-id
                     :content (vector part) :role "assistant"))
         (response
          (append
           (list :id response-id :object "response" :created_at created
                 :completed_at (if completed created nil) :status status :model "test-model"
                 :output (vector item)
                 :usage (list :input_tokens (length ids) :output_tokens token-count
                              :total_tokens (+ (length ids) token-count)
                              :input_tokens_details (list :cached_tokens 0)))
           (unless completed
             (list :incomplete_details (list :reason "max_output_tokens")))))
         (frames
          (append
           (list
            (nl-llm-server--responses-event
             "response.created"
             (list :type "response.created" :response created-response))
            (nl-llm-server--responses-event
             "response.in_progress"
             (list :type "response.in_progress" :response created-response))
            (nl-llm-server--responses-event
             "response.output_item.added"
             (list :type "response.output_item.added" :output_index 0
                   :item (list :type "message" :status "in_progress" :id message-id
                               :content [] :role "assistant")))
            (nl-llm-server--responses-event
             "response.content_part.added"
             (list :type "response.content_part.added" :item_id message-id
                   :output_index 0 :content_index 0
                   :part (list :type "output_text" :text ""))))
           (nreverse delta-frames)
           (list
            (nl-llm-server--responses-event
             "response.output_text.done"
             (list :type "response.output_text.done" :item_id message-id
                   :output_index 0 :content_index 0 :text text))
            (nl-llm-server--responses-event
             "response.content_part.done"
             (list :type "response.content_part.done" :item_id message-id
                   :output_index 0 :content_index 0 :part part))
            (nl-llm-server--responses-event
             "response.output_item.done"
             (list :type "response.output_item.done" :output_index 0 :item item))
            (nl-llm-server--responses-event
             (if completed "response.completed" "response.incomplete")
             (list :type (if completed "response.completed" "response.incomplete")
                   :response response :timings timings))))))
    (apply #'concat frames)))

(defun nl-llm-server--responses-completion (body)
  "Return a non-streaming Responses object for BODY."
  (let* ((messages (nl-llm-server--responses-messages (plist-get body :input)))
         (prompt (funcall (plist-get nl-llm-server-backend :render) messages))
         (params (copy-sequence body))
         (_ (setq params (plist-put params :prompt prompt)))
         (_ (when (plist-member params :max_output_tokens)
              (setq params (plist-put params :max_tokens
                                      (plist-get params :max_output_tokens)))))
         (answer (nl-llm-server--completion params "/v1/chat/completions"))
         (choice (aref (plist-get answer :choices) 0))
         (text (plist-get (plist-get choice :message) :content))
         (finish (plist-get choice :finish_reason))
         (completed (equal finish "stop"))
         (status (if completed "completed" "incomplete"))
         (created (floor (float-time)))
         (info (funcall (plist-get nl-llm-server-backend :model-info)))
         (usage (plist-get answer :usage))
         (output
          (if (string-empty-p text) []
            (vector
             (list :content (vector (list :type "output_text" :annotations []
                                         :logprobs [] :text text))
                   :id "msg-test" :role "assistant" :status status
                   :type "message")))))
    (list :completed_at (if completed created nil) :created_at created
          :id "resp-test" :model (plist-get info :id) :object "response"
          :output output :status status
          :incomplete_details (unless completed (list :reason "max_output_tokens"))
          :usage (list :input_tokens (plist-get usage :prompt_tokens)
                       :output_tokens (plist-get usage :completion_tokens)
                       :total_tokens (plist-get usage :total_tokens)
                       :input_tokens_details (list :cached_tokens 0)))))

(defun nl-llm-server--query-value (query name)
  "Return parameter NAME from QUERY, or nil when it is absent."
  (when query
    (catch 'found
      (dolist (pair (split-string query "&" t))
        (let ((equal-at (string-match "=" pair)))
          (when (and equal-at (equal (substring pair 0 equal-at) name))
            (throw 'found
                   (nl-llm-server--url-decode (substring pair (1+ equal-at)))))))))
    )

(defun nl-llm-server--url-decode (value)
  "Decode ASCII percent escapes and plus signs in query VALUE."
  (let ((index 0) (pieces nil))
    (while (< index (length value))
      (let ((char (aref value index)))
        (cond
         ((and (= char ?%) (<= (+ index 3) (length value))
               (string-match-p "\\`[[:xdigit:]][[:xdigit:]]\\'"
                               (substring value (1+ index) (+ index 3))))
          (push (unibyte-string (string-to-number
                                 (substring value (1+ index) (+ index 3)) 16)) pieces)
          (setq index (+ index 3)))
         ((= char ?+)
          (push (encode-coding-string " " 'utf-8 t) pieces)
          (setq index (1+ index)))
         (t (push (encode-coding-string
                   (substring value index (1+ index)) 'utf-8 t) pieces)
            (setq index (1+ index))))))
    (decode-coding-string (apply #'concat (nreverse pieces)) 'utf-8)))

(defun nl-llm-server--stream-store (conversation-id data)
  "Store completed SSE DATA for CONVERSATION-ID with bounded retention."
  (let ((cancelled (gethash conversation-id nl-llm-server-stream-cancelled)))
    (remhash conversation-id nl-llm-server-stream-cancelled)
    (unless cancelled
      (let* ((previous (gethash conversation-id nl-llm-server-stream-sessions))
             (encoded (encode-coding-string data 'utf-8 t))
             (total-bytes (string-bytes encoded))
             (dropped-prefix (max 0 (- total-bytes (* 4 1024 1024))))
             (stored (substring encoded dropped-prefix)))
        (puthash conversation-id
                 (list :data stored :dropped-prefix dropped-prefix
                       :total-bytes total-bytes
                       :started-at (or (plist-get previous :started-at)
                                       (floor (float-time)))
                       :readers (plist-get previous :readers)
                       :completed-at (floor (float-time)))
                 nl-llm-server-stream-sessions)
        (nl-llm-server--stream-finish-readers conversation-id)))))

(defun nl-llm-server--stream-append (conversation-id data)
  "Append UTF-8 SSE DATA to the active CONVERSATION-ID replay buffer."
  (unless (gethash conversation-id nl-llm-server-stream-cancelled)
    (let* ((previous (gethash conversation-id nl-llm-server-stream-sessions))
           (chunk (encode-coding-string data 'utf-8 t))
           (old-data (or (plist-get previous :data) ""))
           (combined (concat old-data chunk))
           (overflow (max 0 (- (string-bytes combined) (* 4 1024 1024))))
           (data (substring combined overflow)))
      (puthash conversation-id
               (list :data data
                     :dropped-prefix (+ (or (plist-get previous :dropped-prefix) 0)
                                        overflow)
                     :total-bytes (+ (or (plist-get previous :total-bytes) 0)
                                     (string-bytes chunk))
                     :started-at (or (plist-get previous :started-at)
                                     (floor (float-time)))
                     :readers (plist-get previous :readers)
                     :completed-at nil)
               nl-llm-server-stream-sessions)
      (dolist (reader (plist-get (gethash conversation-id
                                         nl-llm-server-stream-sessions) :readers))
        (nl-llm-server--stream-reader-write reader
                                            (gethash conversation-id
                                                     nl-llm-server-stream-sessions))))))

(defun nl-llm-server--stream-chunk (data)
  "Return DATA in HTTP/1.1 chunk framing."
  (if (string-empty-p data) ""
    (format "%X\r\n%s\r\n" (string-bytes data) data)))

(defun nl-llm-server--stream-reader-write (process session)
  "Send available bytes in SESSION to attached PROCESS."
  (let* ((reader (process-get process 'nl-llm-stream-reader))
         (offset (and reader (aref reader 1)))
         (dropped (plist-get session :dropped-prefix))
         (total (plist-get session :total-bytes))
         (data (plist-get session :data)))
    (when (and offset (process-live-p process))
      (if (< offset dropped)
          (nl-llm-server--stream-reader-finish process)
        (when (< offset total)
          (let* ((start (- offset dropped))
                 (piece (substring data start)))
            (process-send-string process (nl-llm-server--stream-chunk piece))
            (aset reader 1 total)))))))

(defun nl-llm-server--stream-reader-finish (process)
  "Terminate the chunked response for attached reader PROCESS."
  (when (process-live-p process)
    (process-send-string process "0\r\n\r\n"))
  (process-put process 'nl-llm-stream-reader nil))

(defun nl-llm-server--stream-finish-readers (conversation-id)
  "Finish every attached reader for CONVERSATION-ID."
  (let ((session (gethash conversation-id nl-llm-server-stream-sessions)))
    (dolist (reader (plist-get session :readers))
      (nl-llm-server--stream-reader-finish reader))
    (when session
      (setq session (plist-put session :readers nil))
      (puthash conversation-id session nl-llm-server-stream-sessions))))

(defun nl-llm-server--stream-reader-open (process conversation-id offset data headers)
  "Start a chunked stream on PROCESS at absolute OFFSET for CONVERSATION-ID."
  (let* ((session (gethash conversation-id nl-llm-server-stream-sessions))
         (response (nl-llm-http-response 200 "" "text/event-stream" headers))
         (separator (string-match "\r\n\r\n" response))
         (head (substring response 0 separator)))
    (setq head (replace-regexp-in-string
                "Content-Length: 0\r\n" "Transfer-Encoding: chunked\r\n" head))
    (process-put process 'nl-llm-stream-reader (vector conversation-id offset))
    (setq session (plist-put session :readers
                             (cons process (plist-get session :readers))))
    (puthash conversation-id session nl-llm-server-stream-sessions)
    (process-send-string process
                         (concat head "\r\n\r\n"
                                 (nl-llm-server--stream-chunk data)))))

(defun nl-llm-server--stream-gc ()
  "Expire completed stream sessions older than b13726's 300 second TTL."
  (let ((cutoff (- (floor (float-time)) 300)) expired)
    (maphash (lambda (id session)
               (let ((completed (plist-get session :completed-at)))
                 (when (and completed (<= completed cutoff))
                   (push id expired))))
             nl-llm-server-stream-sessions)
    (dolist (id expired)
      (remhash id nl-llm-server-stream-sessions))))

(defun nl-llm-server--stream-delete (conversation-id)
  "Cancel active CONVERSATION-ID work and evict its replay session."
  (let ((state (gethash conversation-id nl-llm-server-stream-jobs))
        (cancel (plist-get nl-llm-server-backend :generate-cancel)))
    (when state
      (aset state 1 t)
      (puthash conversation-id t nl-llm-server-stream-cancelled)
      (when cancel (funcall cancel (aref state 0))))
    (nl-llm-server--stream-finish-readers conversation-id)
    (remhash conversation-id nl-llm-server-stream-jobs)
    (remhash conversation-id nl-llm-server-stream-sessions)))

(defun nl-llm-server--stream-lookup (conversation-ids)
  "Return matching completed stream metadata for CONVERSATION-IDS."
  (let (found)
    (dolist (requested conversation-ids)
      (when (stringp requested)
        (maphash
         (lambda (id session)
           (when (or (equal id requested)
                     (string-prefix-p (concat requested "::") id))
             (push (list :conversation_id id
                         :is_done (and (plist-get session :completed-at) t)
                         :total_bytes (plist-get session :total-bytes)
                         :started_at (plist-get session :started-at)
                         :completed_at (plist-get session :completed-at)) found)))
         nl-llm-server-stream-sessions)))
    (vconcat (nreverse found))))

(defun nl-llm-server--valid-slot-filename-p (filename)
  "Return non-nil when FILENAME passes b13726's slot filename checks."
  (and (stringp filename) (> (length filename) 0) (<= (string-bytes filename) 255)
       (not (string-match-p "\\.\\." filename))
       (not (string-match-p "[/\\\\:*?\"<>|[:cntrl:]]" filename))
       (not (string-match-p "\\`[ ]\\|[ .]\\'" filename))))

(defun nl-llm-server--slot-list-with-active-requests (slots backend)
  "Return SLOTS updated with busy state tracked for BACKEND requests."
  (let* ((state (gethash backend nl-llm-server--slot-queues))
         (desired (or (plist-get state :active) 0))
         (busy (cl-count-if (lambda (slot)
                              (nl-llm-server--json-true-p
                               (plist-get slot :is_processing)))
                            (append slots nil)))
         (extra (max 0 (- desired busy))))
    (if (= extra 0)
        slots
      (vconcat
       (mapcar (lambda (slot)
                 (if (or (nl-llm-server--json-true-p
                          (plist-get slot :is_processing))
                         (= extra 0))
                     slot
                   (setq extra (1- extra))
                   (plist-put (copy-sequence slot) :is_processing t)))
               (append slots nil))))))

(defun nl-llm-server--parse-api-key-list (input)
  "Parse comma-separated API keys from INPUT like b13726's CSV parser."
  (let ((index 0) (length (length input)) field quoted fields)
    (while (< index length)
      (let ((character (aref input index)))
        (cond
         ((= character ?\")
          (if quoted
              (if (and (< (1+ index) length)
                       (= (aref input (1+ index)) ?\"))
                  (progn (push ?\" field)
                         (setq index (1+ index)))
                (setq quoted nil))
            (if (null field)
                (setq quoted t)
              (push ?\" field))))
         ((and (= character ?,) (not quoted))
          (push (apply #'string (nreverse field)) fields)
          (setq field nil))
         (t (push character field))))
      (setq index (1+ index)))
    (push (apply #'string (nreverse field)) fields)
    (nreverse fields)))

(defun nl-llm-server--auth-p (headers)
  "Return non-nil when HEADERS satisfy the configured API key."
  (let* ((authorization (nl-llm-http--header-value headers "authorization"))
         (provided (if (and authorization (not (string-empty-p authorization)))
                       authorization
                     (nl-llm-http--header-value headers "x-api-key")))
         (provided (if (and provided (string-prefix-p "Bearer " provided))
                       (substring provided 7) provided))
         (configured (cond ((null nl-llm-server-api-key) nil)
                           ((stringp nl-llm-server-api-key)
                            (delq nil (mapcar (lambda (key)
                                               (unless (string-empty-p key) key))
                                             (nl-llm-server--parse-api-key-list
                                              nl-llm-server-api-key))))
                           ((listp nl-llm-server-api-key) nl-llm-server-api-key))))
    (or (null configured)
        (and provided (member provided configured)))))

(defun nl-llm-server--probability-log (probability)
  "Convert positive PROBABILITY to b13726's log probability number."
  (if (and (numberp probability) (> probability 0))
      (log (float probability))
    -3.4028234663852886e38))

(defun nl-llm-server--probability-entry (id piece probability)
  "Build a completion probability object for ID, PIECE, and PROBABILITY."
  (list :id id :token piece
        :bytes (vconcat (string-to-list (encode-coding-string piece 'utf-8 t)))
        :logprob (nl-llm-server--probability-log probability)))

(defun nl-llm-server--token-logprob (id piece probabilities top-count)
  "Convert callback PROBABILITIES for token ID and PIECE to OAI JSON."
  (let* ((probabilities
          (cond ((numberp probabilities) (list :prob probabilities))
                ((vectorp probabilities) (append probabilities nil))
                (t probabilities)))
         (chosen (and (listp probabilities) (keywordp (car probabilities))
                      (plist-get probabilities :prob)))
         (top (if (and (listp probabilities) (keywordp (car probabilities)))
                  (plist-get probabilities :top)
                probabilities))
         (candidates (cond ((vectorp top) (append top nil))
                           ((and (listp top) (keywordp (car top))) (list top))
                           ((listp top) top)))
         (chosen (or chosen
                     (plist-get
                      (cl-find-if (lambda (candidate)
                                    (equal (plist-get candidate :id) id)) candidates)
                      :prob)
                     (and (numberp probabilities) probabilities))))
    (when (numberp chosen)
      (let ((top-entries
             (cl-loop for candidate in candidates
                      for index from 0
                      while (or (null top-count) (< index top-count))
                      collect (nl-llm-server--probability-entry
                               (plist-get candidate :id)
                               (or (plist-get candidate :piece)
                                   (plist-get candidate :token) "")
                               (or (plist-get candidate :prob) 0)))))
        (append (nl-llm-server--probability-entry id piece chosen)
                (list :top_logprobs (vconcat top-entries)))))))

(defun nl-llm-server--choice-logprobs (choice)
  "Return the OpenAI logprobs object for completion CHOICE."
  (when (nth 3 choice)
    (list :content (vconcat (nth 3 choice)))))

(defun nl-llm-server--prompt-subprompt-valid-p (prompt)
  "Return non-nil when PROMPT matches one b13726 input subprompt shape."
  (cond
   ((stringp prompt) t)
   ((nl-llm-server--json-object-p prompt)
    (let ((value (plist-get prompt :prompt_string)))
      (and (plist-member prompt :prompt_string)
           (or (stringp value)
               (and (or (listp value)
                        (and (vectorp value) (not (stringp value))))
                    (cl-every (lambda (item)
                                (or (stringp item) (numberp item)
                                    (eq item t) (eq item :json-false)))
                              (nl-llm-server--token-array-items value)))))))
   ((or (listp prompt) (and (vectorp prompt) (not (stringp prompt))))
    (let ((items (nl-llm-server--token-array-items prompt)))
      (or (cl-every #'integerp items)
          (and (cl-some #'integerp items)
               (cl-some #'stringp items)
               (cl-every (lambda (item)
                           (or (integerp item) (stringp item))) items)))))
   (t nil)))

(defun nl-llm-server--prompt-input-error (prompt)
  "Return b13726's error message for invalid COMPLETIONS PROMPT."
  (let ((generic
         "\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens."))
    (cond
     ((nl-llm-server--json-object-p prompt)
      (let ((value (plist-get prompt :prompt_string)))
        (cond
         ((plist-member prompt :multimodal_data)
          "Multimodal data provided, but model does not support multimodal requests.")
         ((not (plist-member prompt :prompt_string)) generic)
         ((stringp value) nil)
         ((or (listp value)
              (and (vectorp value) (not (stringp value))))
          (let ((invalid
                 (cl-find-if (lambda (item)
                               (not (or (stringp item) (numberp item)
                                        (eq item t) (eq item :json-false))))
                             (nl-llm-server--token-array-items value))))
            (when invalid
              (concat "[json.exception.type_error.302] type must be number, but is "
                      (nl-llm-server--json-type invalid)))))
         (t (concat "[json.exception.type_error.302] type must be string, but is "
                    (nl-llm-server--json-type value))))))
     ((and (or (listp prompt)
               (and (vectorp prompt) (not (stringp prompt))))
           (not (nl-llm-server--json-object-p prompt)))
      (let ((items (nl-llm-server--token-array-items prompt)))
        (cond
         ((null items) "\"prompt\" must not be empty")
         ((cl-some #'integerp items)
          (unless (nl-llm-server--prompt-subprompt-valid-p prompt) generic))
         ((catch 'invalid
            (dolist (item items)
              (unless (nl-llm-server--prompt-subprompt-valid-p item)
                (throw 'invalid t))))
          generic)
         (t nil))))
     ((nl-llm-server--prompt-subprompt-valid-p prompt) nil)
     (t generic))))

(defun nl-llm-server--prompt-subprompt-tokens (prompt)
  "Return token IDs for one already validated PROMPT subprompt."
  (let ((tokenize (plist-get nl-llm-server-backend :tokenize)))
    (cond
     ((stringp prompt) (funcall tokenize prompt t))
     ((nl-llm-server--json-object-p prompt)
      (let ((value (plist-get prompt :prompt_string)))
        (if (stringp value)
            (funcall tokenize value t)
          (nl-llm-server--tokenize-input value t))))
     (t (nl-llm-server--tokenize-input prompt t)))))

(defun nl-llm-server--completion-prompt-ids (prompt)
  "Return b13726-compatible token ID lists for COMPLETIONS PROMPT."
  (if (and (or (listp prompt)
               (and (vectorp prompt) (not (stringp prompt))))
           (not (nl-llm-server--json-object-p prompt))
           (not (cl-some #'integerp
                         (nl-llm-server--token-array-items prompt))))
      (mapcar #'nl-llm-server--prompt-subprompt-tokens
              (nl-llm-server--token-array-items prompt))
    (list (nl-llm-server--prompt-subprompt-tokens prompt))))

(defun nl-llm-server--completion (body path)
  "Create a non-streaming completion response for BODY and PATH."
  (let* ((prompt (or (and (or (not (equal path "/v1/chat/completions"))
                              (not (plist-member body :messages))
                              (plist-member body :input))
                          (plist-get body :prompt))
                     (and (equal path "/v1/chat/completions")
                          (funcall (plist-get nl-llm-server-backend :render)
                                   (plist-get body :messages)))
                     ""))
         (prompt-id-lists
          (if (member path '("/completion" "/v1/completions"))
              (nl-llm-server--completion-prompt-ids prompt)
            (list (funcall (plist-get nl-llm-server-backend :tokenize) prompt))))
         (ids (car prompt-id-lists))
         (params (nl-llm-server--completion-parameters body path))
         (choice-count (if (equal path "/completion") 1
                         (nl-llm-server--choice-count body)))
         (want-probabilities
          (if (equal path "/v1/chat/completions")
              (> (or (plist-get params :n_probs) 0) 0)
            (> (or (plist-get params :n_probs) 0) 0)))
         (top-count
          (if (equal path "/v1/chat/completions")
              (plist-get params :n_probs)
            (plist-get params :n_probs))))
    (let (choices result total-tokens (choice-index 0))
      (dolist (prompt-ids prompt-id-lists)
        (dotimes (_ choice-count)
          (let (pieces token-probabilities (count 0) generated)
            (setq generated
                  (nl-llm-server--generate
                   prompt-ids params
                   (lambda (id piece probabilities)
                     (push piece pieces)
                     (when want-probabilities
                       (let ((entry (nl-llm-server--token-logprob
                                     id piece probabilities top-count)))
                         (when entry (push entry token-probabilities))))
                     (setq count (1+ count)))))
            (unless result (setq result generated))
            (push (list choice-index (apply #'concat (nreverse pieces)) count
                        (nreverse token-probabilities)) choices)
            (setq choice-index (1+ choice-index)
                  total-tokens (+ (or total-tokens 0) count)))))
      (setq choices (nreverse choices))
      (let* ((text (cadar choices))
             (n (caddar choices))
             (usage (list :prompt_tokens (length ids) :completion_tokens total-tokens
                          :total_tokens (+ (length ids) total-tokens)
                          :prompt_tokens_details (list :cached_tokens 0)))
             (prompt-ms (or (plist-get result :prompt-ms) 0.0))
             (predicted-ms (or (plist-get result :predicted-ms) 0.0))
             (timings (list :cache_n (or (plist-get result :cache-n) 0)
                            :prompt_n (- (length ids) (or (plist-get result :cache-n) 0))
                            :prompt_ms prompt-ms
                            :prompt_per_token_ms (if (> (length ids) 0)
                                                     (/ prompt-ms (length ids)) 0.0)
                            :prompt_per_second (if (> prompt-ms 0)
                                                   (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                            :predicted_n total-tokens :predicted_ms predicted-ms
                            :predicted_per_token_ms (if (> total-tokens 0)
                                                        (/ predicted-ms total-tokens) 0.0)
                            :predicted_per_second (if (> predicted-ms 0)
                                                      (/ (* 1000.0 total-tokens) predicted-ms) 0.0))))
      (cond
       ((equal path "/completion")
        (let* ((info (funcall (plist-get nl-llm-server-backend :model-info)))
               (prompt-ms (or (plist-get result :prompt-ms) 0.0))
               (predicted-ms (or (plist-get result :predicted-ms) 0.0))
               (stop-reason (or (plist-get result :stop-reason) "limit"))
               (settings
                (list :seed (or (plist-get params :seed) 4294967295)
                      :temperature (or (plist-get params :temperature) 0.800000011920929)
                      :dynatemp_range (or (plist-get params :dynatemp_range) 0.0)
                      :dynatemp_exponent (or (plist-get params :dynatemp_exponent) 1.0)
                      :top_k (or (plist-get params :top_k) 40)
                      :top_p (or (plist-get params :top_p) 0.949999988079071)
                      :min_p (or (plist-get params :min_p) 0.05000000074505806)
                      :top_n_sigma (or (plist-get params :top_n_sigma) -1.0)
                      :xtc_probability (or (plist-get params :xtc_probability) 0.0)
                      :xtc_threshold (or (plist-get params :xtc_threshold) 0.100000001490116120000000149011612)
                      :typical_p (or (plist-get params :typical_p) 1.0)
                      :repeat_last_n (or (plist-get params :repeat_last_n) 64)
                      :repeat_penalty (or (plist-get params :repeat_penalty) 1.0)
                      :presence_penalty (or (plist-get params :presence_penalty) 0.0)
                      :frequency_penalty (or (plist-get params :frequency_penalty) 0.0)
                      :dry_multiplier (or (plist-get params :dry_multiplier) 0.0)
                      :dry_base (or (plist-get params :dry_base) 1.75)
                      :dry_allowed_length (or (plist-get params :dry_allowed_length) 2)
                      :dry_penalty_last_n (or (plist-get params :dry_penalty_last_n) 64)
                      :dry_sequence_breakers
                      (or (plist-get params :dry_sequence_breakers) ["\n" ":" "\"" "*"])
                      :mirostat (or (plist-get params :mirostat) 0)
                      :mirostat_tau (or (plist-get params :mirostat_tau) 5.0)
                      :mirostat_eta (or (plist-get params :mirostat_eta) 0.100000001490116120000000149011612)
                      :adaptive_target (min 1.0 (or (plist-get params :adaptive_target) -1.0))
                      :adaptive_decay (or (plist-get params :adaptive_decay) 0.8999999761581421)
                      :stop (vconcat (nl-llm-server--stop-sequences params))
                      :max_tokens (or (plist-get params :n_predict) -1)
                      :n_predict (or (plist-get params :n_predict) -1)
                      :n_keep (or (plist-get params :n_keep) 0)
                      :n_discard (or (plist-get params :n_discard) 0)
                      :ignore_eos (and (nl-llm-server--json-true-p
                                        (plist-get params :ignore_eos)) t)
                      :stream (and (nl-llm-server--json-true-p
                                    (plist-get params :stream)) t)
                      :logit_bias []
                      :n_probs (or (plist-get params :n_probs) 0)
                      :min_keep (or (plist-get params :min_keep) 0)
                      :grammar (or (plist-get params :grammar) "")
                      :grammar_lazy (and (nl-llm-server--json-true-p
                                          (plist-get params :grammar_lazy)) t)
                      :grammar_triggers (or (plist-get params :grammar_triggers) [])
                      :preserved_tokens
                      (let ((tokens (or (plist-get params :preserved_tokens) nil))
                            (tokenize (plist-get nl-llm-server-backend :tokenize)))
                        (vconcat
                         (apply #'append
                                (mapcar (lambda (token)
                                          (if (stringp token)
                                              (funcall tokenize token)
                                            (list token)))
                                        (if (vectorp tokens) (append tokens nil) tokens)))))
                      :chat_format "Content-only"
                      :reasoning_format (or (plist-get params :reasoning_format) "deepseek")
                      :reasoning_in_content nil
                      :generation_prompt ""
                      :samplers (or (plist-get params :samplers)
                                    ["penalties" "dry" "top_n_sigma" "top_k" "typ_p"
                                     "top_p" "min_p" "xtc" "temperature"])
                      :speculative.types (or (plist-get params :speculative.types) "none")
                      :timings_per_token (and (nl-llm-server--json-true-p
                                               (plist-get params :timings_per_token)) t)
                      :post_sampling_probs (and (nl-llm-server--json-true-p
                                                 (plist-get params :post_sampling_probs)) t)
                      :backend_sampling (and (nl-llm-server--json-true-p
                                              (plist-get params :backend_sampling)) t)
                      :lora
                      (let ((adapters (plist-get params :lora)))
                        (if (or (null adapters) (eq adapters :json-null)) []
                          (vconcat
                           (mapcar (lambda (_adapter) (list :id -1 :scale 0.0))
                                   (if (vectorp adapters) (append adapters nil) adapters))))))))
          (setq settings (nl-llm-server--float32-tree settings))
          (list :index 0 :content text :tokens [] :id_slot 0
                :stop (not (equal stop-reason "none")) :model (plist-get info :id)
                :tokens_predicted n :tokens_evaluated (length ids)
                :generation_settings settings :prompt prompt :has_new_line nil
                :truncated nil :stop_type (if (= n 0) "none"
                                              (if (equal stop-reason "stop")
                                                  "eos" stop-reason))
                :stopping_word (or (plist-get result :stop-sequence) "")
                :tokens_cached (length ids)
                :timings (list :cache_n (or (plist-get result :cache-n) 0)
                               :prompt_n (- (length ids) (or (plist-get result :cache-n) 0))
                               :prompt_ms prompt-ms
                               :prompt_per_token_ms (if (> (length ids) 0) (/ prompt-ms (length ids)) 0.0)
                               :prompt_per_second (if (> prompt-ms 0) (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                               :predicted_n n :predicted_ms predicted-ms
                               :predicted_per_token_ms (if (> n 0) (/ predicted-ms n) 0.0)
                               :predicted_per_second (if (> predicted-ms 0) (/ (* 1000.0 n) predicted-ms) 0.0)))))
       ((equal path "/v1/completions")
        (list :id "chatcmpl-test" :object "text_completion" :created (floor (float-time))
              :system_fingerprint "b1-test"
              :model "test-model"
              :choices (vconcat (mapcar (lambda (choice)
                                          (list :text (cadr choice) :index (car choice)
                                                :logprobs
                                                (nl-llm-server--choice-logprobs choice)
                                                :finish_reason
                                                (if (member (plist-get result :stop-reason)
                                                            '("stop" "word" "eos"))
                                                    "stop" "length")))
                                        choices))
              :timings timings
              :usage usage))
       (t
        (list :id "chatcmpl-test" :object "chat.completion" :created (floor (float-time))
              :system_fingerprint "b1-test"
              :model "test-model"
              :choices (vconcat (mapcar (lambda (choice)
                                          (append
                                           (list :index (car choice)
                                                 :message (list :role "assistant" :content (cadr choice))
                                                 :finish_reason
                                                 (if (member (plist-get result :stop-reason)
                                                             '("stop" "word" "eos"))
                                                     "stop" "length"))
                                           (when (nl-llm-server--choice-logprobs choice)
                                             (list :logprobs
                                                   (nl-llm-server--choice-logprobs choice)))))
                                        choices))
              :timings timings
              :usage usage)))))))

(defun nl-llm-server--anthropic-messages (body)
  "Convert Anthropic BODY's system prompt and messages to backend messages."
  (let ((system (plist-get body :system))
        (messages (plist-get body :messages))
        system-text converted)
    (setq system-text
          (cond
           ((stringp system) system)
           ((and (plist-member body :system)
                 (nl-llm-server--json-array-p system))
            (mapconcat
             (lambda (block)
               (if (and (nl-llm-server--json-object-p block)
                        (equal (plist-get block :type) "text"))
                   (or (plist-get block :text) "")
                 ""))
             system ""))
           (t nil)))
    (when (and system-text
               (string-prefix-p "x-anthropic-billing-header:" system-text))
      (let ((index (string-match "cch=" system-text 27)))
        (when index
          (let ((replace (+ index 4)))
            (when (and (< (+ replace 5) (length system-text))
                       (= (aref system-text (+ replace 5)) ?\;))
              (dotimes (offset 5)
                (aset system-text (+ replace offset) ?f)))))))
    (when system-text
      (push (list :role "system" :content system-text) converted))
    (dolist (message
             (mapcar (lambda (message)
                       (if (nl-llm-server--json-object-p message)
                           message
                         (list :role "")))
                     (when (nl-llm-server--json-array-p messages)
                       (if (vectorp messages) (append messages nil) messages))))
      (let* ((role (or (plist-get message :role) ""))
             (has-content (plist-member message :content))
             (content (plist-get message :content)))
        (cond
         ((not has-content)
          (unless (equal role "assistant")
            (push message converted)))
         ((not (nl-llm-server--json-array-p content))
          (push message converted))
         (t
          (let (parts calls results reasoning)
            (dolist (block (if (and (vectorp content) (not (stringp content)))
                               (append content nil) content))
              (let ((kind (and (nl-llm-server--json-object-p block)
                               (plist-get block :type))))
                (cond
                 ((equal kind "text")
                  (push (list :type "text" :text (or (plist-get block :text) "")) parts))
                 ((equal kind "thinking")
                  (push (or (plist-get block :thinking) "") reasoning))
                 ((equal kind "image")
                  (let* ((source (plist-get block :source))
                         (source-type (plist-get source :type))
                         (url (cond
                               ((equal source-type "base64")
                                (format "data:%s;base64,%s"
                                        (or (plist-get source :media_type) "image/jpeg")
                                        (or (plist-get source :data) "")))
                               ((equal source-type "url") (plist-get source :url)))))
                    (when url
                      (push (list :type "image_url" :image_url (list :url url)) parts))))
                 ((equal kind "tool_use")
                  (push (list :id (or (plist-get block :id) "") :type "function"
                              :function
                              (list :name (or (plist-get block :name) "")
                                    :arguments
                                    (nl-llm-server--json-dump
                                     (or (plist-get block :input) '(:json-object t)))))
                        calls))
                 ((equal kind "tool_result")
                  (let* ((result (plist-get block :content))
                         (items (if (and (vectorp result) (not (stringp result)))
                                    (append result nil) result))
                         result-text result-parts keep-parts)
                    (cond
                     ((stringp result)
                      (push (list :role "tool"
                                  :tool_call_id (or (plist-get block :tool_use_id) "")
                                  :content result) results))
                     ((nl-llm-server--json-array-p result)
                      (dolist (item items)
                        (let ((result-kind (and (nl-llm-server--json-object-p item)
                                                (plist-get item :type))))
                          (cond
                           ((equal result-kind "text")
                            (push (or (plist-get item :text) "") result-text)
                            (push (list :type "text" :text
                                        (or (plist-get item :text) "")) result-parts))
                           ((equal result-kind "image")
                            (let* ((source (plist-get item :source))
                                   (source-type (plist-get source :type))
                                   (url (cond
                                         ((equal source-type "base64")
                                          (format "data:%s;base64,%s"
                                                  (or (plist-get source :media_type) "image/jpeg")
                                                  (or (plist-get source :data) "")))
                                         ((equal source-type "url")
                                          (plist-get source :url)))))
                              (when url
                                (setq keep-parts t)
                                (push (list :type "image_url" :image_url (list :url url))
                                      result-parts))))
                           ((equal result-kind "tool_reference")
                            (setq keep-parts t)
                            (push (list :type "tool_reference"
                                        :name (or (plist-get item :tool_name) ""))
                                  result-parts)))))
                      (push (list :role "tool"
                                  :tool_call_id (or (plist-get block :tool_use_id) "")
                                  :content (if keep-parts
                                               (nreverse result-parts)
                                             (mapconcat #'identity
                                                        (nreverse result-text) "")))
                            results))
                     (t
                      (push (list :role "tool"
                                  :tool_call_id (or (plist-get block :tool_use_id) "")
                                  :content "") results))))))))
            (setq parts (nreverse parts)
                  calls (nreverse calls)
                  results (nreverse results)
                  reasoning (mapconcat #'identity (nreverse reasoning) ""))
            (when (or parts calls (not (string-empty-p reasoning)))
              (let ((converted-message (list :role role)))
                (cond
                 ((and (= (length parts) 1)
                       (equal (plist-get (car parts) :type) "text"))
                  (setq converted-message
                        (plist-put converted-message :content
                                   (plist-get (car parts) :text))))
                 (parts
                  (setq converted-message (plist-put converted-message :content parts)))
                 (t
                  (setq converted-message (plist-put converted-message :content ""))))
                (when calls
                  (setq converted-message (plist-put converted-message :tool_calls calls)))
                (when (not (string-empty-p reasoning))
                  (setq converted-message
                        (plist-put converted-message :reasoning_content reasoning)))
                (push converted-message converted)))
            (dolist (result (nreverse results))
              (push result converted)))))))
    (nreverse converted)))

(defun nl-llm-server--backend-parameter-key (key)
  "Translate JSON PARAMETER key KEY to its backend plist key."
  (or (cdr (assq key '((:max_tokens . :n_predict)
                       (:top_p . :top-p) (:top_k . :top-k)
                       (:stop_sequences . :stop)
                       (:chat_template_kwargs . :chat-template-kwargs)
                       (:id_slot . :id-slot)
                       (:thinking_budget_tokens . :thinking-budget-tokens)
                       (:reasoning_effort . :reasoning-effort)
                       (:metadata_user_id . :metadata-user-id)
                       (:__metadata_user_id . :metadata-user-id))))
      (intern (concat ":" (replace-regexp-in-string "_" "-"
                                                    (substring (symbol-name key) 1))))))

(defun nl-llm-server--stop-sequence-value (result)
  "Return nonempty stop sequence from generation RESULT, or nil."
  (let ((sequence (plist-get result :stop-sequence)))
    (if (and (stringp sequence) (string-empty-p sequence)) nil sequence)))

(defun nl-llm-server--anthropic-generation-params (body)
  "Convert Anthropic BODY generation settings like b13726's chat converter."
  (let ((params (list :n_predict
                      (nl-llm-server--json-int32-or-default
                       (plist-get body :max_tokens) 4096))))
    (dolist (mapping '((:temperature . :temperature)
                       (:top_p . :top-p)
                       (:top_k . :top-k)
                       (:stream . :stream)
                       (:chat_template_kwargs . :chat-template-kwargs)
                       (:id_slot . :id-slot)))
      (when (plist-member body (car mapping))
        (setq params (plist-put params (cdr mapping)
                                (plist-get body (car mapping))))))
    (when (plist-member body :stop_sequences)
      (setq params (plist-put params :stop (plist-get body :stop_sequences))))
    (let ((thinking (plist-get body :thinking)))
      (when (and (nl-llm-server--json-object-p thinking)
                 (equal (plist-get thinking :type) "enabled"))
        (setq params (plist-put params :thinking-budget-tokens
                                (or (plist-get thinking :budget_tokens) 10000)))))
    (let* ((output (plist-get body :output_config))
           (effort (and (nl-llm-server--json-object-p output)
                        (plist-get output :effort))))
      (when (and (stringp effort) (not (string-empty-p effort)))
        (setq params (plist-put params :reasoning-effort effort))))
    (let* ((metadata (plist-get body :metadata))
           (user-id (and (nl-llm-server--json-object-p metadata)
                         (plist-get metadata :user_id))))
      (when (and (stringp user-id) (not (string-empty-p user-id)))
        (setq params (plist-put params :metadata-user-id user-id))))
    (let ((tools (plist-get body :tools)))
      (when (and (plist-member body :tools)
                 (nl-llm-server--json-array-p tools))
        (setq params
              (plist-put params :tools
                         (delq nil
                               (mapcar
                                (lambda (tool)
                                  (when (nl-llm-server--json-object-p tool)
                                    (let ((converted
                                           (list :type "function"
                                                 :function
                                                 (list :name (or (plist-get tool :name) "")
                                                       :description (or (plist-get tool :description) "")
                                                       :parameters (or (plist-get tool :input_schema)
                                                                       '(:json-object t))))))
                                      (when (plist-member tool :defer_loading)
                                        (setq converted
                                              (plist-put converted :defer_loading
                                                         (plist-get tool :defer_loading))))
                                      converted)))
                                tools))))))
    (let ((choice (plist-get body :tool_choice)))
      (when (nl-llm-server--json-object-p choice)
        (pcase (plist-get choice :type)
          ("auto" (setq params (plist-put params :tool-choice "auto")))
          ("any" (setq params (plist-put params :tool-choice "required")))
          ("tool" (setq params
                         (plist-put params :tool-choice
                                    (list :type "function"
                                          :function (list :name
                                                          (plist-get choice :name)))))))))
    (let ((extra (plist-get body :extra_params)))
      (when (nl-llm-server--json-object-p extra)
        (let ((tail (if (eq (car extra) :json-object) (cddr extra) extra)))
          (while tail
            (setq params (plist-put params
                                    (nl-llm-server--backend-parameter-key (car tail))
                                    (cadr tail))
                  tail (cddr tail))))))
    params))

(defun nl-llm-server--messages (body)
  "Create a non-streaming Anthropic style message for BODY."
  (let* ((messages (nl-llm-server--anthropic-messages body))
         (prompt (funcall (plist-get nl-llm-server-backend :render) messages))
         (ids (funcall (plist-get nl-llm-server-backend :tokenize) prompt))
         (pieces nil) (count 0)
         (result (nl-llm-server--generate
                          ids
                          (nl-llm-server--anthropic-generation-params body)
                          (lambda (_id piece _prob)
                            (push piece pieces)
                            (setq count (1+ count)))))
         (info (funcall (plist-get nl-llm-server-backend :model-info)))
         (text (apply #'concat (nreverse pieces)))
         (stop-reason (if (member (plist-get result :stop-reason)
                                  '("stop" "word" "eos"))
                          "end_turn" "max_tokens")))
    (list :id "msg-test" :type "message" :role "assistant"
          :model (plist-get info :id)
          :content (if (string-empty-p text) []
                       (vector (list :type "text" :text text)))
          :stop_reason stop-reason :stop_sequence
          (nl-llm-server--stop-sequence-value result)
          :usage (list :cache_read_input_tokens (or (plist-get result :cache-n) 0)
                       :input_tokens (- (length ids) (or (plist-get result :cache-n) 0))
                       :output_tokens count)
          :timings (let ((prompt-ms (or (plist-get result :prompt-ms) 0.0))
                         (predicted-ms (or (plist-get result :predicted-ms) 0.0)))
                     (list :cache_n (or (plist-get result :cache-n) 0)
                           :prompt_n (- (length ids) (or (plist-get result :cache-n) 0))
                           :prompt_ms prompt-ms
                           :prompt_per_token_ms (if (> (length ids) 0)
                                                    (/ prompt-ms (length ids)) 0.0)
                           :prompt_per_second (if (> prompt-ms 0)
                                                  (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                           :predicted_n count :predicted_ms predicted-ms
                           :predicted_per_token_ms (if (> count 0)
                                                       (/ predicted-ms count) 0.0)
                           :predicted_per_second (if (> predicted-ms 0)
                                                     (/ (* 1000.0 count) predicted-ms) 0.0))))))

(defun nl-llm-server--messages-stream (body)
  "Return an Anthropic Messages SSE body for BODY."
  (let* ((prompt (funcall (plist-get nl-llm-server-backend :render)
                          (nl-llm-server--anthropic-messages body)))
         (ids (funcall (plist-get nl-llm-server-backend :tokenize) prompt))
         (info (funcall (plist-get nl-llm-server-backend :model-info)))
         (params (nl-llm-server--anthropic-generation-params body))
         (pieces nil) (n 0) result frames)
    (setq result
          (nl-llm-server--generate ids params
                   (lambda (_id piece _prob)
                     (push piece pieces)
                     (setq n (1+ n)))))
    (setq pieces (nreverse pieces))
    (cl-labels ((event (name object)
                  (concat "event: " name "\ndata: "
                          (nl-llm-server--json object) "\n\n")))
      (push (event "message_start"
                   (list :type "message_start"
                         :message (list :id "msg-test" :type "message"
                                        :role "assistant" :content []
                                        :model (plist-get info :id)
                                        :stop_reason :json-null :stop_sequence :json-null
                                        :usage (list :cache_read_input_tokens
                                                     (or (plist-get result :cache-n) 0)
                                                     :input_tokens
                                                     (- (length ids)
                                                        (or (plist-get result :cache-n) 0))
                                                     :output_tokens 0)))) frames)
      (when (cl-some (lambda (piece) (not (string-empty-p piece))) pieces)
        (push (event "content_block_start"
                     (list :type "content_block_start" :index 0
                           :content_block (list :type "text" :text ""))) frames)
        (dolist (piece pieces)
          (unless (string-empty-p piece)
            (push (event "content_block_delta"
                         (list :type "content_block_delta" :index 0
                               :delta (list :type "text_delta" :text piece))) frames)))
        (push (event "content_block_stop" (list :type "content_block_stop" :index 0)) frames))
      (let* ((prompt-ms (or (plist-get result :prompt-ms) 0.0))
             (predicted-ms (or (plist-get result :predicted-ms) 0.0))
             (stop (if (member (plist-get result :stop-reason)
                               '("stop" "word" "eos"))
                       "end_turn" "max_tokens")))
        (push (event "message_delta"
                     (list :type "message_delta"
                           :delta (list :stop_reason stop
                                        :stop_sequence (or (nl-llm-server--stop-sequence-value result)
                                                           :json-null))
                           :usage (list :output_tokens n)
                           :timings (list :cache_n (or (plist-get result :cache-n) 0)
                                          :prompt_n (- (length ids)
                                                       (or (plist-get result :cache-n) 0))
                                          :prompt_ms prompt-ms
                                          :prompt_per_token_ms
                                          (if (> (length ids) 0)
                                              (/ prompt-ms (length ids)) 0.0)
                                          :prompt_per_second
                                          (if (> prompt-ms 0)
                                              (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                                          :predicted_n n :predicted_ms predicted-ms
                                          :predicted_per_token_ms
                                          (if (> n 0) (/ predicted-ms n) 0.0)
                                          :predicted_per_second
                                          (if (> predicted-ms 0)
                                              (/ (* 1000.0 n) predicted-ms) 0.0)))) frames))
      (push (event "message_stop" (list :type "message_stop")) frames)
      (apply #'concat (nreverse frames)))))

(defun nl-llm-server--completion-stream (body)
  "Return an OpenAI text completion SSE stream for BODY."
  (let* ((prompt (plist-get body :prompt))
         (prompt-id-lists (nl-llm-server--completion-prompt-ids prompt))
         (ids (car prompt-id-lists))
         (prompt-count (length prompt-id-lists))
         (params (nl-llm-server--n-probs-parameters
                  (nl-llm-server--n-predict-parameters body)))
         (created (floor (float-time)))
         (identifier "chatcmpl-test")
         (choice-count (nl-llm-server--choice-count body))
         (top-count (plist-get params :n_probs))
         (want-probabilities (and (numberp top-count) (> top-count 0)))
         (candidates nil) frames)
    (let ((prompt-index 0))
      (dolist (prompt-ids prompt-id-lists)
        (dotimes (choice-index choice-count)
          (let ((pieces nil) (probabilities nil) (token-count 0) result)
            (setq result
                  (nl-llm-server--generate
                   prompt-ids params
                   (lambda (token piece probs)
                     (push piece pieces)
                     (push (and want-probabilities
                                (nl-llm-server--token-logprob
                                 token piece probs top-count))
                           probabilities)
                     (setq token-count (1+ token-count)))))
            (push (list (+ prompt-index (* choice-index prompt-count))
                        (nreverse pieces) (nreverse probabilities)
                        token-count result)
                  candidates)))
        (setq prompt-index (1+ prompt-index))))
    (setq candidates (nreverse candidates))
    (cl-labels ((frame (choice &optional usage timings)
                  (concat "data: "
                          (nl-llm-server--json
                           (append (list :id identifier :object "text_completion"
                                         :created created :model "test-model"
                                         :system_fingerprint "b1-test"
                                         :choices (vector choice))
                                   (when usage (list :usage usage))
                                   (when timings (list :timings timings))))
                          "\n\n"))
                (candidate-timings (candidate)
                  (let* ((n (nth 3 candidate))
                         (result (nth 4 candidate))
                         (prompt-ms (or (plist-get result :prompt-ms) 0.0))
                         (predicted-ms (or (plist-get result :predicted-ms) 0.0)))
                    (list :cache_n (or (plist-get result :cache-n) 0)
                          :prompt_n (- (length ids) (or (plist-get result :cache-n) 0))
                          :prompt_ms prompt-ms
                          :prompt_per_token_ms (if (> (length ids) 0)
                                                   (/ prompt-ms (length ids)) 0.0)
                          :prompt_per_second (if (> prompt-ms 0)
                                                 (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                          :predicted_n n :predicted_ms predicted-ms
                          :predicted_per_token_ms (if (> n 0) (/ predicted-ms n) 0.0)
                          :predicted_per_second (if (> predicted-ms 0)
                                                    (/ (* 1000.0 n) predicted-ms) 0.0)))))
      (dolist (candidate candidates)
        (let ((index (nth 0 candidate))
              (pieces (nth 1 candidate))
              (probabilities (nth 2 candidate))
              (result (nth 4 candidate))
              (token-count (nth 3 candidate)))
          (cl-loop for piece in pieces for probability in probabilities do
                   (push (frame (list :text piece :index index
                                      :logprobs (and probability
                                                     (list :content
                                                           (vector probability)))
                                      :finish_reason nil))
                         frames))
          (push (frame
                 (list :text "" :index index :logprobs nil
                       :finish_reason
                       (if (member (plist-get result :stop-reason)
                                   '("stop" "word" "eos"))
                           "stop" "length"))
                 (list :completion_tokens token-count
                       :prompt_tokens (length ids)
                       :total_tokens (+ token-count (length ids))
                       :prompt_tokens_details (list :cached_tokens 0))
                 (candidate-timings candidate))
                frames)))
    (concat (apply #'concat (nreverse frames)) "data: [DONE]\n\n"))))

(defun nl-llm-server--chat-stream (body)
  "Return an OpenAI chat completion SSE body for BODY."
  (let* ((prompt (funcall (plist-get nl-llm-server-backend :render)
                          (plist-get body :messages)))
         (ids (funcall (plist-get nl-llm-server-backend :tokenize) prompt))
         (info (funcall (plist-get nl-llm-server-backend :model-info)))
         (params (nl-llm-server--completion-parameters
                  body "/v1/chat/completions"))
         (id "chatcmpl-test") (created (floor (float-time)))
         (count (nl-llm-server--choice-count body))
         (want-logprobs (> (or (plist-get params :n_probs) 0) 0))
         (top-count (plist-get params :n_probs))
         (conversation-id nl-llm-server--active-stream-id)
         frames)
    (cl-labels ((frame (choice &optional timings)
                  (concat "data: "
                          (nl-llm-server--json
                           (append (list :choices (vector choice)
                                         :created created :id id
                                         :model (plist-get info :id)
                                         :system_fingerprint "b1-test"
                                         :object "chat.completion.chunk")
                                   (when timings (list :timings timings))))
                          "\n\n"))
                (usage-frame (usage timings)
                  (concat "data: "
                          (nl-llm-server--json
                           (append (list :choices [] :created created :id id
                                         :model (plist-get info :id)
                                         :system_fingerprint "b1-test"
                                         :object "chat.completion.chunk" :usage usage)
                                   (when timings (list :timings timings))))
                          "\n\n"))
                (candidate-timings (candidate)
                  (let* ((n (nth 2 candidate))
                         (result (nth 3 candidate))
                         (prompt-ms (or (plist-get result :prompt-ms) 0.0))
                         (predicted-ms (or (plist-get result :predicted-ms) 0.0)))
                    (list :cache_n (or (plist-get result :cache-n) 0)
                          :prompt_n (- (length ids) (or (plist-get result :cache-n) 0))
                          :prompt_ms prompt-ms
                          :prompt_per_token_ms (if (> (length ids) 0)
                                                   (/ prompt-ms (length ids)) 0.0)
                          :prompt_per_second (if (> prompt-ms 0)
                                                 (/ (* 1000.0 (length ids)) prompt-ms) 0.0)
                          :predicted_n n :predicted_ms predicted-ms
                          :predicted_per_token_ms (if (> n 0) (/ predicted-ms n) 0.0)
                          :predicted_per_second (if (> predicted-ms 0)
                                                    (/ (* 1000.0 n) predicted-ms) 0.0)))))
      (dotimes (index count)
        (let ((pieces nil) (logprobs nil) (n 0) result)
          (let ((chunk (frame (list :finish_reason nil :index index
                                    :delta (list :role "assistant" :content nil)))))
            (push chunk frames)
            (when conversation-id
              (nl-llm-server--stream-append conversation-id chunk)))
          (setq result
                (nl-llm-server--generate ids params
                         (lambda (token piece probabilities)
                           (push piece pieces)
                           (let ((logprob
                                  (and want-logprobs
                                       (nl-llm-server--token-logprob
                                        token piece probabilities top-count))))
                             (push logprob logprobs)
                             (unless (string-empty-p piece)
                               (let ((chunk
                                      (frame
                                       (append (list :finish_reason nil :index index
                                                     :delta (list :content piece))
                                               (when logprob
                                                 (list :logprobs
                                                       (list :content
                                                             (vector logprob))))))))
                                 (push chunk frames)
                                 (when conversation-id
                                   (nl-llm-server--stream-append
                                    conversation-id chunk)))))
                           (setq n (1+ n)))))
          (let* ((candidate (list index (nreverse pieces) n result
                                  (nreverse logprobs)))
                 (timings (candidate-timings candidate))
                 (finish
                  (frame (list :finish_reason
                               (if (member (plist-get result :stop-reason)
                                           '("stop" "word" "eos"))
                                   "stop" "length")
                               :index index
                               :delta (make-hash-table :test #'equal))
                         (unless (plist-get (plist-get body :stream_options)
                                            :include_usage)
                           timings))))
            (push finish frames)
            (when conversation-id
              (nl-llm-server--stream-append conversation-id finish))
            (when (plist-get (plist-get body :stream_options) :include_usage)
              (let ((chunk
                     (usage-frame
                      (list :prompt_tokens (length ids)
                            :completion_tokens n
                            :total_tokens (+ (length ids) n)
                            :prompt_tokens_details (list :cached_tokens 0))
                      timings)))
                (push chunk frames)
                (when conversation-id
                  (nl-llm-server--stream-append conversation-id chunk)))))))
      (let ((done "data: [DONE]\n\n"))
        (when conversation-id
          (nl-llm-server--stream-append conversation-id done))
        (concat (apply #'concat (nreverse frames)) done)))))

(defun nl-llm-server--router-model-path-p (method path query)
  "Return non-nil when METHOD and PATH may target a named model child.
QUERY is the raw request query string."
  (or (and (equal method "POST")
           (member path '("/completion" "/v1/completions"
                          "/v1/chat/completions"
                          "/v1/chat/completions/control"
                          "/v1/chat/completions/input_tokens"
                          "/v1/responses" "/responses"
                          "/v1/responses/input_tokens" "/responses/input_tokens"
                          "/v1/messages" "/v1/messages/count_tokens"
                          "/v1/audio/transcriptions" "/tts" "/v1/audio/speech"
                          "/infill" "/tokenize" "/detokenize"
                          "/apply-template" "/embedding" "/embeddings"
                          "/v1/embeddings" "/rerank" "/reranking"
                          "/v1/rerank" "/v1/reranking" "/v1/systemone"
                          "/props" "/lora-adapters")))
      (and (equal method "GET")
           (member path '("/metrics" "/lora-adapters" "/slots" "/props"))
           (or (not (equal path "/props"))
               (nl-llm-server--query-value query "model")))
      (and (equal method "POST")
           (string-match-p "\\`/slots/[0-9]+\\'" path))))

(defun nl-llm-server--router-proxy-route (method target query body headers)
  "Dispatch a model-targeted request to a selected child backend.
Router backend callbacks are `:router-model-state' (NAME -> plist with
`:name' and `:status') and `:router-child-backend' (NAME -> backend plist).
Lifecycle callbacks are responsible for starting and stopping child work."
  (let* ((model-name (if (equal method "GET")
                         (nl-llm-server--query-value query "model")
                       (plist-get body :model)))
         (state-hook (plist-get nl-llm-server-backend :router-model-state))
         (child-hook (plist-get nl-llm-server-backend :router-child-backend))
         (load-hook (plist-get nl-llm-server-backend :router-load))
         (autoload-text (nl-llm-server--query-value query "autoload"))
         (autoload (if (string-empty-p (or autoload-text ""))
                       (plist-get nl-llm-server-backend :router-autoload)
                     (member autoload-text '("true" "1"))))
         (state (and (stringp model-name) (funcall state-hook model-name))))
    (cond
     ((or (not (stringp model-name)) (string-empty-p model-name))
      (list 400 (cdr (nl-llm-server--error
                      400 "model name is missing from the request" 400
                      "invalid_request_error")) nil))
     ((null state)
      (list 400 (cdr (nl-llm-server--error
                      400 (format "model '%s' not found" model-name) 400
                      "invalid_request_error")) nil))
     ((not (equal (plist-get state :status) "loaded"))
      (if (not autoload)
          (list 400 (cdr (nl-llm-server--error
                          400 "model is not loaded" 400
                          "invalid_request_error")) nil)
        (if (not load-hook)
            (list 400 (cdr (nl-llm-server--error
                            400 "model is not loaded" 400
                            "invalid_request_error")) nil)
          (let ((loaded (funcall load-hook (list :model model-name))))
            (if (/= (car loaded) 200)
                loaded
              (let ((backend (funcall child-hook
                                      (or (plist-get state :name) model-name))))
                (if backend
                    (let ((nl-llm-server-backend backend)
                          (nl-llm-server--router-child-request t))
                      (nl-llm-server--route method target body headers))
                  (list 503
                        (cdr (nl-llm-server--error
                              503 "model is not running" 503 "server_error"))
                        nil))))))))
     (t
      (let* ((canonical (or (plist-get state :name) model-name))
             (backend (funcall child-hook canonical)))
        (if backend
            (let ((nl-llm-server-backend backend)
                  (nl-llm-server--router-child-request t))
              (nl-llm-server--route method target body headers))
          (list 503
                (cdr (nl-llm-server--error
                      503 "model is not running" 503 "server_error")) nil)))))))

(defun nl-llm-server--route (method target body headers)
  "Return (STATUS OBJECT CONTENT-TYPE) for one request."
  (let* ((raw-body body)
         (body (if (or (null body) (nl-llm-server--json-object-p body)
                       (nl-llm-server--json-array-p body))
                   body '(:json-object t)))
         (query-start (string-match "?" target))
         (query (and query-start (substring target (1+ query-start))))
         (path (if query-start (substring target 0 query-start) target))
         (path (if (string-empty-p nl-llm-server-path-prefix)
                   path
                 (if (string-prefix-p nl-llm-server-path-prefix path)
                     (substring path (length nl-llm-server-path-prefix))
                   "/__path_prefix_mismatch__")))
         (path (cond ((equal path "/completions") "/completion")
                     ((equal path "/chat/completions") "/v1/chat/completions")
                     ((equal path "/responses") "/v1/responses")
                     ((equal path "/embedding") "/embeddings")
                     ((equal path "/reranking") "/rerank")
                     ((member path '("/v1/rerank" "/v1/reranking")) "/rerank")
                     ((equal path "/chat/completions/input_tokens")
                      "/v1/chat/completions/input_tokens")
                     ((equal path "/responses/input_tokens")
                      "/v1/responses/input_tokens")
                     ((equal path "/audio/transcriptions")
                      "/v1/audio/transcriptions")
                     ((equal path "/audio/speech") "/v1/audio/speech")
                     (t path)))
         (schema-error
          (and (equal method "POST")
               (nl-llm-server--json-object-p body)
               (not (and (member path '("/completion" "/v1/completions"))
                         (not (plist-member body :prompt))))
               (not (and (equal path "/v1/responses")
                         (not (plist-member body :input))))
               (not (and (equal path "/v1/messages")
                         (not (plist-member body :messages))))
               (nl-llm-server--schema-type-error body path)))
         (responses-error
          (and (equal method "POST") (equal path "/v1/responses")
               (nl-llm-server--responses-conversion-error body)))
         (chat-option-error
          (and (equal method "POST")
               (nl-llm-server--chat-option-error body path)))
         (media-input-error
          (and (equal method "POST")
               (nl-llm-server--media-input-error body path)))
         (message-count-error
          (and (equal method "POST")
               (equal path "/v1/messages/count_tokens")
               (nl-llm-server--json-object-p body)
               (if (not (plist-member body :messages))
                   (nl-llm-server--server-error-route "'messages' is required")
                 (let* ((messages (nl-llm-server--anthropic-messages body))
                        (validation
                         (and (nl-llm-server--json-array-p messages)
                              (nl-llm-server--messages-validation-error messages)))
                        (error-text
                         (and (nl-llm-server--json-array-p messages)
                              (nl-llm-server--message-parser-error messages))))
                   (or validation
                       (and error-text
                            (nl-llm-server--server-error-route error-text)))))))
         (anthropic-message-error
          (and (equal method "POST") (equal path "/v1/messages")
               (nl-llm-server--json-object-p body)
               (if (not (plist-member body :messages))
                   (nl-llm-server--server-error-route "'messages' is required")
                 (let* ((messages (nl-llm-server--anthropic-messages body))
                        (validation
                         (and (nl-llm-server--json-array-p messages)
                              (nl-llm-server--messages-validation-error messages)))
                        (error-text
                         (and (nl-llm-server--json-array-p messages)
                              (nl-llm-server--message-parser-error messages))))
                   (or validation
                       (and error-text
                            (nl-llm-server--server-error-route error-text)))))))
         (stop-error
          (and (equal method "POST")
               (nl-llm-server--json-object-p body)
               (not (and (member path '("/completion" "/v1/completions"))
                         (not (plist-member body :prompt))))
               (member path '("/completion" "/v1/completions"
                              "/v1/chat/completions" "/v1/messages"))
               (nl-llm-server--stop-input-error
                body (if (equal path "/v1/messages") :stop_sequences :stop)))))
    (cond
     ((and (equal method "GET") (member path '("/health" "/v1/health")))
      (list 200 (list :status "ok") nil))
     ((equal method "OPTIONS") (list 200 "" "text/html"))
     ((not (nl-llm-server--auth-p headers))
      (list 401 (cdr (nl-llm-server--error 401 "Invalid API Key" 401 "authentication_error")) nil))
     ((and (not nl-llm-server--router-child-request)
           (plist-get nl-llm-server-backend :router-model-state)
           (nl-llm-server--router-model-path-p method path query))
      (nl-llm-server--router-proxy-route method target query body headers))
     ((and (equal method "POST") raw-body
           (not (nl-llm-server--json-object-p raw-body))
           (member path '("/completion" "/v1/completions" "/v1/chat/completions"
                          "/v1/messages" "/v1/messages/count_tokens"
                          "/v1/responses" "/apply-template")))
      (cond
       ((member path '("/completion" "/v1/completions"))
        (nl-llm-server--invalid-request-route
         (format "[json.exception.type_error.304] cannot use at() with %s"
                 (nl-llm-server--json-type raw-body))))
       ((member path '("/v1/chat/completions" "/apply-template"))
        (nl-llm-server--invalid-request-route "'messages' is required"))
       ((equal path "/v1/responses")
        (nl-llm-server--invalid-request-route "'input' is required"))
       (t (nl-llm-server--server-error-route "'messages' is required"))))
     ((and (equal method "POST") (equal path "/detokenize")
           (nl-llm-server--json-array-p raw-body))
      (list 200 (list :tokens "") nil))
     ((and (equal method "GET") (equal path "/v1/stream"))
      (let* ((conversation-id (nl-llm-server--query-value query "conv_id"))
             (session (and conversation-id
                           (gethash conversation-id nl-llm-server-stream-sessions)))
             (from-text (nl-llm-server--query-value query "from")))
        (cond
         ((or (null conversation-id) (string-empty-p conversation-id))
          (list 400 (cdr (nl-llm-server--error
                          400 "Missing conversation id in path" 400
                          "invalid_request_error")) nil))
         ((null session)
          (list 404 (cdr (nl-llm-server--error
                          404 "Stream not found or expired" 404 "not_found_error")) nil))
         ((and from-text (not (string-match-p "\\`[0-9]+\\'" from-text)))
          (list 400 (cdr (nl-llm-server--error
                          400 "Invalid 'from' offset" 400 "invalid_request_error")) nil))
         ((and from-text
               (< (string-to-number from-text)
                  (plist-get session :dropped-prefix)))
          (list 400 (cdr (nl-llm-server--error
                          400 "Stream offset lost, please restart" 400
                          "invalid_request_error")) nil))
         (t
          (let* ((data (plist-get session :data))
                 (offset (- (if from-text (string-to-number from-text) 0)
                            (plist-get session :dropped-prefix)))
                 (offset (max 0 (min (string-bytes data) offset)))
                 (payload (substring data offset))
                 (route (list 200 payload "text/event-stream")))
            (if (plist-get session :completed-at)
                route
              (append route
                      (list nil
                            (list :stream-follow conversation-id
                                  :offset (+ (plist-get session :dropped-prefix)
                                             offset (string-bytes payload)))))))))))
     ((and (equal method "DELETE") (equal path "/v1/stream"))
      (let ((conversation-id (nl-llm-server--query-value query "conv_id")))
        (if (or (null conversation-id) (string-empty-p conversation-id))
            (list 400 (cdr (nl-llm-server--error
                            400 "Missing conversation id in path" 400
                            "invalid_request_error")) nil)
          (nl-llm-server--stream-delete conversation-id)
          (list 204 "" "application/json; charset=utf-8"))))
     ((and (equal method "POST") (equal path "/v1/streams/lookup"))
      (list 200
            (nl-llm-server--stream-lookup
             (if (nl-llm-server--json-array-p (plist-get body :conversation_ids))
                 (append (plist-get body :conversation_ids) nil) nil))
            "application/json; charset=utf-8"))
     (responses-error responses-error)
     (media-input-error media-input-error)
     (chat-option-error chat-option-error)
     (anthropic-message-error anthropic-message-error)
     ((and (equal method "POST")
           (equal path "/v1/chat/completions")
           (nl-llm-server--reasoning-format-error body path))
      (nl-llm-server--reasoning-format-error body path))
     (schema-error schema-error)
     ((and (equal method "POST")
           (nl-llm-server--reasoning-format-error body path))
      (nl-llm-server--reasoning-format-error body path))
     (message-count-error message-count-error)
     (stop-error
      (list 400 (cdr (nl-llm-server--error
                      400 stop-error 400 "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/completion")
           (numberp (plist-get body :adaptive_decay))
           (> (plist-get body :adaptive_decay) 0.99))
      (list 400
            (list :error
                  (list :code 400
                        :message (format
                                  (concat "Field 'adaptive_decay': Value must be between "
                                          "0.000000 <= value <= 0.990000, but got %.6f")
                                  (plist-get body :adaptive_decay))
                        :type "invalid_request_error")) nil))
     ((and (equal path "/props") (equal method "POST"))
      (let ((update (plist-get nl-llm-server-backend :props-update)))
        (if update (list 200 (funcall update body) nil)
          (list 501 (list :error
                          (list :code 501
                                :message "This server does not support changing global properties. Start it with `--props`"
                                :type "not_supported_error")) nil))))
     ((and (equal path "/props") (equal method "GET"))
      (let ((props (plist-get nl-llm-server-backend :props)))
        (list 200 (if props (funcall props)
                    (funcall (plist-get nl-llm-server-backend :model-info))) nil)))
     ((and (equal method "GET") (member path '("/models" "/v1/models"))
           (plist-get nl-llm-server-backend :router-model-list))
      (list 200
            (funcall (plist-get nl-llm-server-backend :router-model-list) query)
            nil))
     ((and (equal method "POST") (equal path "/models/load")
           (plist-get nl-llm-server-backend :router-load))
      (funcall (plist-get nl-llm-server-backend :router-load) body))
     ((and (equal method "POST") (equal path "/models/unload")
           (plist-get nl-llm-server-backend :router-unload))
      (funcall (plist-get nl-llm-server-backend :router-unload) body query))
     ((and (equal method "POST") (equal path "/models"))
      (let ((hook (plist-get nl-llm-server-backend :router-model-add)))
        (if hook (funcall hook body)
          (list 501 (cdr (nl-llm-server--error
                          501 "Router model downloading is not configured"
                          501 "not_supported_error")) nil))))
     ((and (equal method "DELETE") (equal path "/models"))
      (let ((hook (plist-get nl-llm-server-backend :router-model-remove)))
        (if hook (funcall hook query)
          (list 501 (cdr (nl-llm-server--error
                          501 "Router model removal is not configured"
                          501 "not_supported_error")) nil))))
     ((and (equal method "GET") (equal path "/models/sse"))
      (let ((hook (plist-get nl-llm-server-backend :router-model-events)))
        (if hook (funcall hook)
          (list 501 (cdr (nl-llm-server--error
                          501 "Router model event streaming is not configured"
                          501 "not_supported_error")) nil))))
     ((and (equal method "POST")
           (equal path "/v1/chat/completions/control"))
      (let* ((completion-id (plist-get body :id))
             (action (plist-get body :action))
             (control (plist-get nl-llm-server-backend :control)))
        (cond
         ((or (not (stringp completion-id)) (string-empty-p completion-id))
          (list 400 (cdr (nl-llm-server--error
                          400 "missing completion id" 400
                          "invalid_request_error")) nil))
         ((not (equal action "reasoning_end"))
          (list 400 (cdr (nl-llm-server--error
                          400 "unknown control action" 400
                          "invalid_request_error")) nil))
         (control (list 200 (funcall control completion-id action) nil))
         (t (list 501 (cdr (nl-llm-server--error
                            501 "This backend does not implement completion control"
                            501 "not_supported_error")) nil)))))
     ((or (equal path "/models") (equal path "/v1/models"))
      (let* ((info (funcall (plist-get nl-llm-server-backend :model-info)))
             (id (plist-get info :id))
             (model (list :id id :aliases (vector id) :tags [] :object "model"
                          :architecture (list :input_modalities ["text"]
                                              :output_modalities ["text"])
                          :created (plist-get info :created) :owned_by "llamacpp"
                          :meta (list :vocab_type (plist-get info :vocab_type)
                                      :n_vocab (plist-get info :n_vocab)
                                      :n_ctx (plist-get info :n_ctx)
                                      :n_ctx_train (plist-get info :n_ctx_train)
                                      :n_embd (plist-get info :n_embd)
                                      :n_params (plist-get info :n_params)
                                      :size (plist-get info :size)
                                      :ftype (plist-get info :ftype))))
             (cached (list :name id :model id :modified_at "" :size "" :digest ""
                           :type "model" :description "" :tags [""]
                           :capabilities ["completion"] :parameters ""
                           :details (list :parent_model "" :format "gguf" :family ""
                                          :families [""] :parameter_size ""
                                          :quantization_level ""))))
        (list 200 (list :object "list" :models (vector cached) :data (vector model)) nil)))
     ((and (not (equal method "POST"))
           (member path '("/completion" "/v1/completions"
                          "/v1/chat/completions" "/v1/responses"
                          "/v1/chat/completions/control"
                          "/v1/chat/completions/input_tokens"
                          "/v1/responses/input_tokens"
                          "/v1/messages" "/v1/messages/count_tokens"
                          "/v1/audio/transcriptions" "/tts" "/v1/audio/speech"
                          "/infill" "/tokenize" "/detokenize"
                          "/apply-template" "/embeddings" "/v1/embeddings"
                          "/rerank" "/v1/systemone")))
      (list 404 (cdr (nl-llm-server--error 404 "File Not Found" 404 "not_found_error")) nil))
     ((and (not (equal method "POST"))
           (string-match-p "\\`/slots/[0-9]+\\'" path))
      (list 404 (cdr (nl-llm-server--error 404 "File Not Found" 404 "not_found_error")) nil))
     ((and (equal method "POST")
           (member path '("/completion" "/v1/completions"))
           (not (plist-member body :prompt)))
      (list 400 (list :error
                      (list :code 400
                            :message "[json.exception.out_of_range.403] key 'prompt' not found"
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/completions")
           (nl-llm-server--prompt-input-error (plist-get body :prompt)))
      (list 400
            (list :error
                  (list :code 400
                        :message (nl-llm-server--prompt-input-error
                                  (plist-get body :prompt))
                        :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/chat/completions")
           (not (plist-member body :messages)))
      (list 400 (list :error
                      (list :code 400 :message "'messages' is required"
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/chat/completions")
           (plist-member body :top_logprobs)
           (not (eq (plist-get body :top_logprobs) :json-null))
           (not (eq (plist-get body :logprobs) t)))
      (list 400 (list :error
                      (list :code 400
                            :message "top_logprobs requires logprobs to be set to true"
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/chat/completions")
           (eq (plist-get body :logprobs) t)
           (eq (plist-get body :stream) t)
           (plist-get body :tools))
      (list 400 (list :error
                      (list :code 400
                            :message "logprobs is not supported with tools + stream"
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST")
           (member path '("/v1/completions" "/v1/chat/completions"))
           (plist-member body :logprobs)
           (not (numberp (plist-get body :logprobs)))
           (not (memq (plist-get body :logprobs) '(t :json-false :json-null))))
      (let ((value (plist-get body :logprobs)))
        (list 400
              (list :error
                    (list :code 400
                          :message (concat "Field 'logprobs': "
                                           "[json.exception.type_error.302] "
                                           "type must be number, but is "
                                           (nl-llm-server--json-type value))
                          :type "invalid_request_error")) nil)))
     ((and (equal method "POST")
           (member path '("/completion" "/v1/completions"
                          "/v1/chat/completions"))
           (nl-llm-server--n-predict-schema-error body))
      (nl-llm-server--n-predict-schema-error body))
     ((and (equal method "POST")
           (member path '("/completion" "/v1/completions"))
           (nl-llm-server--n-probs-schema-error body))
      (nl-llm-server--n-probs-schema-error body))
     ((and (equal method "POST")
           (member path '("/v1/completions" "/v1/chat/completions"))
           (plist-member body :n)
           (not (eq (plist-get body :n) :json-null))
           (not (numberp (plist-get body :n)))
           (not (memq (plist-get body :n) '(t :json-false))))
      (list 400 (list :error
                      (list :code 400
                            :message (concat "Field 'n': "
                                             (plist-get
                                              (plist-get
                                               (cadr (nl-llm-server--type-error
                                                      "number" (plist-get body :n)))
                                               :error)
                                              :message))
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST")
           (member path '("/v1/completions" "/v1/chat/completions"))
           (plist-member body :n)
           (not (eq (plist-get body :n) :json-null))
           (let* ((maximum (or (plist-get
                               (funcall (plist-get nl-llm-server-backend :model-info))
                               :n-slots) 1))
                  (count (nl-llm-server--json-int32 (plist-get body :n))))
             (or (< count 1) (> count maximum))))
      (let* ((maximum (or (plist-get
                           (funcall (plist-get nl-llm-server-backend :model-info))
                           :n-slots) 1))
             (count (nl-llm-server--json-int32 (plist-get body :n))))
        (list 400 (list :error
                        (list :code 400
                              :message (format "Field 'n': Value must be between 1 <= value <= %s, but got %s"
                                               maximum count)
                              :type "invalid_request_error")) nil)))
     ((and (not (equal method "POST"))
           (member path '("/completion" "/v1/completions"
                          "/v1/chat/completions" "/tokenize")))
      (list 404 (cdr (nl-llm-server--error 404 "File Not Found" 404 "not_found_error")) nil))
     ((and (equal method "POST")
           (member path '("/completion" "/v1/completions"))
           (not (plist-member body :prompt)))
      (list 400 (list :error
                      (list :code 400
                            :message "[json.exception.out_of_range.403] key 'prompt' not found"
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/chat/completions")
           (not (plist-member body :messages)))
      (list 400 (list :error
                      (list :code 400 :message "'messages' is required"
                            :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/responses")
           (not (plist-member body :input)))
      (list 400 (list :error (list :code 400 :message "'input' is required"
                                   :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/responses")
           (not (or (stringp (plist-get body :input))
                    (listp (plist-get body :input)))))
      (list 400 (list :error (list :code 400
                                   :message "'input' must be a string or array of objects"
                                   :type "invalid_request_error")) nil))
     ((and (equal method "POST") (equal path "/v1/responses")
           (listp (plist-get body :input))
           (cl-some (lambda (item)
                      (or (not (nl-llm-server--json-object-p item))
                          (nl-llm-server--responses-item-error item)))
                    (plist-get body :input)))
      (let* ((item (cl-find-if
                    (lambda (value)
                      (or (not (nl-llm-server--json-object-p value))
                          (nl-llm-server--responses-item-error value)))
                    (plist-get body :input)))
             (message (if (nl-llm-server--json-object-p item)
                          (nl-llm-server--responses-item-error item)
                        "Cannot determine type of 'item'")))
        (list 400 (list :error (list :code 400 :message message
                                   :type "invalid_request_error")) nil)))
     ((or (equal path "/completion") (equal path "/v1/completions")
          (equal path "/v1/chat/completions"))
      (cond
       ((and (equal path "/v1/completions")
             (nl-llm-server--json-true-p (plist-get body :stream)))
        (list 200 (nl-llm-server--completion-stream body) "text/event-stream"))
       ((and (equal path "/v1/chat/completions")
             (nl-llm-server--json-true-p (plist-get body :stream)))
        (let* ((data (nl-llm-server--chat-stream body))
               (conversation-id
                (nl-llm-http--header-value headers "x-conversation-id")))
          (when (and conversation-id (not (string-empty-p conversation-id)))
            (nl-llm-server--stream-store conversation-id data))
          (list 200 data "text/event-stream")))
       (t (list 200 (nl-llm-server--completion body path) nil))))
     ((equal path "/v1/responses")
      (if (nl-llm-server--json-true-p (plist-get body :stream))
          (list 200 (nl-llm-server--responses-stream body) "text/event-stream")
        (list 200 (nl-llm-server--responses-completion body) nil)))
     ((and (equal method "POST")
           (equal path "/v1/chat/completions/input_tokens"))
      (let ((messages (plist-get body :messages)))
        (cond
         ((not (plist-member body :messages))
          (list 400 (list :error (list :code 400
                                       :message "'messages' is required"
                                       :type "invalid_request_error")) nil))
         ((nl-llm-server--messages-validation-error messages)
          (nl-llm-server--messages-validation-error messages))
         (t (list 200 (list :object "response.input_tokens"
                            :input_tokens
                            (nl-llm-server--input-token-count messages)) nil)))))
     ((and (equal method "POST")
           (equal path "/v1/responses/input_tokens"))
      (let ((input (plist-get body :input)))
        (cond
         ((not (plist-member body :input))
          (list 400 (list :error (list :code 400 :message "'input' is required"
                                       :type "invalid_request_error")) nil))
         ((not (or (stringp input)
                   (and (listp input) (not (nl-llm-server--json-object-p input)))
                   (and (vectorp input) (not (stringp input)))))
          (list 400 (list :error
                          (list :code 400
                                :message "'input' must be a string or array of objects"
                                :type "invalid_request_error")) nil))
         (t (list 200 (list :object "response.input_tokens"
                            :input_tokens
                            (nl-llm-server--input-token-count
                             (nl-llm-server--responses-messages input))) nil)))))
     ((and (equal method "POST") (equal path "/v1/messages/count_tokens")
           (not (plist-member body :messages)))
      (list 500 (list :error (list :code 500 :message "'messages' is required"
                                   :type "server_error")) nil))
     ((equal path "/v1/messages/count_tokens")
      (let* ((messages (nl-llm-server--anthropic-messages body))
             (prompt (funcall (plist-get nl-llm-server-backend :render) messages))
             (ids (funcall (plist-get nl-llm-server-backend :tokenize) prompt)))
        (list 200 (list :input_tokens (length ids)) nil)))
     ((and (equal method "POST") (equal path "/v1/messages")
           (not (plist-member body :messages)))
      (list 500 (list :error (list :code 500 :message "'messages' is required"
                                   :type "server_error")) nil))
     ((and (equal method "POST") (equal path "/v1/messages")
           (not (plist-member body :messages)))
      (list 500 (list :error (list :code 500 :message "'messages' is required"
                                   :type "server_error")) nil))
     ((equal path "/v1/messages")
      (if (nl-llm-server--json-true-p (plist-get body :stream))
          (list 200 (nl-llm-server--messages-stream body) "text/event-stream")
        (list 200 (nl-llm-server--messages body) nil)))
     ((equal path "/infill")
      (let ((infill (plist-get nl-llm-server-backend :infill)))
        (if infill
            (list 200 (funcall infill body) nil)
          (list 501
                (list :error
                      (list :code 501
                            :message (concat "Infill is not supported by this model: "
                                             "prefix token is missing. "
                                             "suffix token is missing. "
                                             "middle token is missing. ")
                            :type "not_supported_error")) nil))))
     ((and (equal method "POST")
           (member path '("/v1/audio/transcriptions" "/tts" "/v1/audio/speech")))
      (let* ((key (cond ((equal path "/v1/audio/transcriptions") :audio-transcriptions)
                        ((equal path "/tts") :tts)
                        (t :audio-speech)))
             (hook (plist-get nl-llm-server-backend key)))
        (if hook
            (funcall hook body)
          (list 501 (cdr (nl-llm-server--error
                          501 (format "This backend does not implement %s" path)
                          501 "not_supported_error")) nil))))
     ((and (equal method "POST") (equal path "/v1/systemone"))
      (let ((hook (plist-get nl-llm-server-backend :systemone)))
        (if hook
            (funcall hook body)
          (list 501 (cdr (nl-llm-server--error
                          501 "This backend does not implement decision inference"
                          501 "not_supported_error")) nil))))
     ((and (equal method "POST") (equal path "/tokenize")
           (not (nl-llm-server--json-object-p raw-body)))
      (list 200 (list :tokens []) nil))
     ((and (equal method "POST") (equal path "/tokenize")
           (plist-member body :content)
           (let ((content (plist-get body :content)))
             (not (or (stringp content)
                      (and (listp content)
                           (not (nl-llm-server--json-object-p content)))
                      (and (vectorp content) (not (stringp content)))))))
      (nl-llm-server--type-error "string" (plist-get body :content)))
     ((and (equal method "POST") (equal path "/tokenize")
           (listp (plist-get body :content))
           (not (nl-llm-server--json-object-p (plist-get body :content)))
           (nl-llm-server--invalid-token-array-item
            (plist-get body :content)))
      (nl-llm-server--type-error
       "number"
       (nl-llm-server--invalid-token-array-item (plist-get body :content))))
     ((and (equal method "POST") (equal path "/detokenize")
           (plist-member body :tokens)
           (let ((tokens (plist-get body :tokens)))
             (not (or (and (listp tokens)
                           (not (nl-llm-server--json-object-p tokens)))
                      (and (vectorp tokens) (not (stringp tokens)))))))
      (nl-llm-server--type-error "array" (plist-get body :tokens)))
     ((and (equal method "POST") (equal path "/detokenize")
           (plist-member body :tokens)
           (listp (plist-get body :tokens))
           (nl-llm-server--invalid-detokenize-item (plist-get body :tokens)))
      (nl-llm-server--type-error "number"
                                 (nl-llm-server--invalid-detokenize-item
                                  (plist-get body :tokens))))
     ((and (equal method "POST") (equal path "/detokenize")
           (plist-member body :tokens)
           (listp (plist-get body :tokens))
           (cl-some (lambda (token)
                      (or (< (nl-llm-server--token-id token) 0)
                          (>= (nl-llm-server--token-id token)
                              (or (plist-get (funcall (plist-get nl-llm-server-backend
                                                                  :model-info))
                                             :n_vocab) 0))))
                    (plist-get body :tokens)))
      (let* ((token (cl-find-if
                     (lambda (item)
                       (or (< (nl-llm-server--token-id item) 0)
                           (>= (nl-llm-server--token-id item)
                               (or (plist-get (funcall (plist-get nl-llm-server-backend
                                                                   :model-info))
                                              :n_vocab) 0))))
                     (plist-get body :tokens)))
             (size (or (plist-get (funcall (plist-get nl-llm-server-backend :model-info))
                                  :n_vocab) 0))
             (index (nl-llm-server--token-id token)))
        (list 500
              (list :error
                    (list :code 500
                          :message (format "vector::_M_range_check: __n (which is %s) >= this->size() (which is %s)"
                                           (if (< index 0) "18446744073709551615" index) size)
                          :type "server_error")) nil)))
     ((equal path "/tokenize")
      (let* ((tokens (if (plist-member body :content)
                         (nl-llm-server--tokenize-input
                          (plist-get body :content)
                          (nl-llm-server--json-true-p (plist-get body :add_special)))
                       nil))
             (response (if (nl-llm-server--json-true-p
                            (plist-get body :with_pieces))
                           (vconcat (mapcar (lambda (id)
                                              (list :id id :piece
                                                    (funcall (plist-get nl-llm-server-backend :detokenize)
                                                             (list id)))) tokens))
                         (vconcat tokens))))
        (list 200 (list :tokens response) nil)))
     ((equal path "/detokenize")
      (list 200
            (list :content
                  (funcall (plist-get nl-llm-server-backend :detokenize)
                           (mapcar #'nl-llm-server--token-id
                                   (nl-llm-server--token-array-items
                                    (plist-get body :tokens)))))
            nil))
     ((and (equal method "POST") (equal path "/apply-template")
           (not (plist-member body :messages)))
      (list 400 (list :error (list :code 400 :message "'messages' is required"
                                   :type "invalid_request_error")) nil))
     ((equal path "/apply-template")
      (list 200 (list :prompt (funcall (plist-get nl-llm-server-backend :render)
                                       (plist-get body :messages))) nil))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (not (or (plist-member body :input) (plist-member body :content))))
      (list 400 (list :error (list :code 400
                                   :message "\"input\" or \"content\" must be provided"
                                   :type "invalid_request_error")) nil))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (plist-member body :encoding_format)
           (not (stringp (plist-get body :encoding_format))))
      (nl-llm-server--type-error "string" (plist-get body :encoding_format)))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (plist-member body :encoding_format)
           (not (member (plist-get body :encoding_format) '("float" "base64"))))
      (list 400 (list :error (list :code 400
                                   :message (concat "The format to return the embeddings in. "
                                                    "Can be either float or base64")
                                   :type "invalid_request_error")) nil))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (or (equal (plist-get body :input) "")
               (equal (plist-get body :content) "")))
      (list 400 (list :error (list :code 400 :message "Input content cannot be empty"
                                   :type "invalid_request_error")) nil))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (nl-llm-server--json-object-p (plist-get body :input))
           (plist-member (plist-get body :input) :prompt_string)
           (not (or (stringp (plist-get (plist-get body :input) :prompt_string))
                    (listp (plist-get (plist-get body :input) :prompt_string)))))
      (nl-llm-server--type-error
       "string" (plist-get (plist-get body :input) :prompt_string)))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (listp (plist-get body :input))
           (null (plist-get body :input)))
      (list 400 (list :error (list :code 400 :message "\"input\" must not be empty"
                                   :type "invalid_request_error")) nil))
     ((and (equal method "POST")
           (member path '("/embeddings" "/v1/embeddings"))
           (plist-get nl-llm-server-backend :embeddings-enabled)
           (plist-member body :input)
           (not (nl-llm-server--embedding-input-valid-p
                 (plist-get body :input))))
      (list 400 (list :error
                      (list :code 400
                            :message (concat "\"prompt\" elements must be a string, a list "
                                             "of tokens, a JSON object containing a prompt "
                                             "string, or a list of mixed strings & tokens.")
                            :type "invalid_request_error")) nil))
     ((or (equal path "/embeddings") (equal path "/v1/embeddings"))
      (if (not (plist-get nl-llm-server-backend :embeddings-enabled))
          (list 501 (list :error (list :code 501
                                       :message "This server does not support embeddings. Start it with `--embeddings`"
                                       :type "not_supported_error")) nil)
        (let* ((input (if (plist-member body :input)
                          (plist-get body :input)
                        (or (plist-get body :content) "")))
               (items (nl-llm-server--embedding-items input))
               (prompt-tokens
                (cl-loop for prompt in items
                         sum (length (funcall
                                      (plist-get nl-llm-server-backend :tokenize)
                                      (nl-llm-server--embedding-text prompt)))))
               (data
                (vconcat
                 (cl-loop for prompt in items for index from 0
                          collect
                          (let ((embedding
                                 (funcall
                                  (plist-get nl-llm-server-backend :embed)
                                  (nl-llm-server--embedding-text prompt))))
                            (append
                             (list :object "embedding" :index index
                                   :embedding
                                   (if (equal (plist-get body :encoding_format) "base64")
                                       (nl-llm-server--embedding-base64 embedding)
                                     embedding))
                             (when (equal (plist-get body :encoding_format) "base64")
                               (list :encoding_format "base64"))))))))
          (list 200 (if (equal path "/embeddings") (list :embedding (plist-get (aref data 0) :embedding))
                      (list :object "list" :data data :model "test-model"
                            :usage (list :prompt_tokens prompt-tokens
                                         :total_tokens prompt-tokens))) nil))))
     ((equal path "/rerank")
      (let ((rerank (plist-get nl-llm-server-backend :rerank)))
        (cond
         ((null rerank)
          (list 501 (list :error (list :code 501
                                       :message "This server does not support reranking. Start it with `--reranking`"
                                       :type "not_supported_error")) nil))
         ((nl-llm-server--rerank-input-error body))
         (t
          (let* ((documents (nl-llm-server--rerank-documents body))
                 (items (if (vectorp documents) (append documents nil) documents))
                 (request (plist-put (copy-sequence body) :top_n
                                     (nl-llm-server--rerank-top-n
                                      (plist-get body :top_n) (length items))))
                 (ranks (funcall rerank request))
                 (info (funcall (plist-get nl-llm-server-backend :model-info))))
            (list 200 (nl-llm-server--rerank-format-response
                       request (or (plist-get info :id) "") ranks items) nil))))))
     ((and (equal method "POST")
           (string-match-p "\\`/slots/[0-9]+\\'" path))
      (let* ((slot (string-to-number (substring path (length "/slots/"))))
             (action (nl-llm-server--query-value query "action"))
             (info (funcall (plist-get nl-llm-server-backend :model-info)))
             (n-slots (or (plist-get info :n-slots) 1))
             (filename (plist-get body :filename))
             (slot-action (plist-get nl-llm-server-backend :slot-action)))
        (cond
         ((null nl-llm-server-slot-save-directory)
          (list 501
                (list :error
                      (list :code 501
                            :message "This server does not support slots action. Start it with `--slot-save-path`"
                            :type "not_supported_error")) nil))
         ((>= slot n-slots)
          (list 400 (cdr (nl-llm-server--error
                          400 "Invalid slot ID" 400 "invalid_request_error")) nil))
         ((not (member action '("save" "restore" "erase")))
          (list 400 (cdr (nl-llm-server--error
                          400 "Invalid action" 400 "invalid_request_error")) nil))
         ((and (member action '("save" "restore"))
               (not (plist-member body :filename)))
          (list 400 (list :error
                          (list :code 400
                                :message (concat "[json.exception.out_of_range.403] "
                                                 "key 'filename' not found")
                                :type "invalid_request_error")) nil))
         ((and (member action '("save" "restore")) (not (stringp filename)))
          (nl-llm-server--type-error "string" filename))
         ((and (member action '("save" "restore"))
               (not (nl-llm-server--valid-slot-filename-p filename)))
          (list 400 (cdr (nl-llm-server--error
                          400 "Invalid filename" 400 "invalid_request_error")) nil))
         (slot-action
          (funcall slot-action action slot filename
                   nl-llm-server-slot-save-directory))
         (t (list 501 (cdr (nl-llm-server--error
                            501 "This backend does not implement slot actions"
                            501 "not_supported_error")) nil)))))
     ((and (equal method "GET") (equal path "/slots"))
      (let* ((info (funcall (plist-get nl-llm-server-backend :model-info)))
             (slot-list (plist-get nl-llm-server-backend :slot-list))
             (n-slots (or (plist-get info :n-slots) 1))
             (n-ctx (or (plist-get info :n_ctx) 0))
             (slots (if slot-list
                        (funcall slot-list)
                      (vconcat (cl-loop for id below n-slots
                                        collect (list :id id :n_ctx n-ctx
                                                      :speculative :json-false
                                                      :is_processing :json-false)))))
             (slots (nl-llm-server--slot-list-with-active-requests
                     slots nl-llm-server-backend))
             (fail-if-busy (nl-llm-server--query-value query "fail_on_no_slot")))
        (if (and fail-if-busy
                 (= 0 (cl-count-if (lambda (slot)
                                     (not (nl-llm-server--json-true-p
                                           (plist-get slot :is_processing))))
                                   (append slots nil))))
            (list 503 (cdr (nl-llm-server--error
                            503 "no slot available" 503 "unavailable_error")) nil)
          (list 200 slots nil))))
     ((equal path "/slots") (list 200 [] nil))
     ((and (equal path "/lora-adapters") (equal method "POST"))
      (let ((set-adapters (plist-get nl-llm-server-backend :lora-set)))
        (cond
         ((not (nl-llm-server--json-array-p body))
          (list 400 (list :error
                          (list :code 400 :message "Request body must be an array"
                                :type "invalid_request_error")) nil))
         (set-adapters (list 200 (funcall set-adapters body) nil))
         (t (list 501 (cdr (nl-llm-server--error
                            501 "This backend does not implement LoRA adapter updates"
                            501 "not_supported_error")) nil)))))
     ((and (equal path "/lora-adapters") (equal method "GET"))
      (let ((get-adapters (plist-get nl-llm-server-backend :lora-get)))
        (list 200 (if get-adapters (funcall get-adapters) []) nil)))
     ((equal path "/metrics")
      (let ((metrics (or (plist-get nl-llm-server-backend :metrics)
                         #'nl-llm-server--metrics-text)))
        (cond
         ((not nl-llm-server-metrics-enabled)
          (list 501 (list :error
                          (list :code 501
                                :message (concat "This server does not support metrics endpoint. "
                                                 "Start it with `--metrics`")
                                :type "not_supported_error")) nil))
         (metrics
          (list 200 (funcall metrics) "text/plain; version=0.0.4"
                `(("Process-Start-Time-Unix" .
                   ,(format "%d" (floor nl-llm-server-start-time))))))
         (t (list 501 (cdr (nl-llm-server--error
                            501 "This backend does not implement metrics"
                            501 "not_supported_error")) nil)))))
     ((and (member method '("GET" "POST"))
           (equal path "/cors-proxy"))
      (let ((hook (plist-get nl-llm-server-backend :cors-proxy)))
        (if hook (funcall hook method path query body headers)
          (list 501 (cdr (nl-llm-server--error
                          501 "CORS proxy is not configured" 501
                          "not_supported_error")) nil))))
     ((and (member method '("GET" "POST"))
           (equal path "/storage/settings"))
      (let ((hook (plist-get nl-llm-server-backend :storage-settings)))
        (if hook (funcall hook method path query body headers)
          (list 501 (cdr (nl-llm-server--error
                          501 "UI settings storage is not configured" 501
                          "not_supported_error")) nil))))
     ((and (or (and (member method '("GET" "POST"))
                    (member path '("/tools" "/tools/tasks/events"
                                   "/tools/tasks/output")))
               (and (equal method "POST") (equal path "/tools/tasks"))
               (and (equal method "DELETE") (equal path "/tools/tasks"))))
      (let ((hook (plist-get nl-llm-server-backend :tools)))
        (if hook (funcall hook method path query body headers)
          (list 501 (cdr (nl-llm-server--error
                          501 "Server tools are not configured" 501
                          "not_supported_error")) nil))))
     ((and nl-llm-server-static-directory (equal method "GET"))
      (let* ((name (if (equal path "/") "index.html" (substring path 1)))
             (file (expand-file-name name nl-llm-server-static-directory)))
        (if (and (file-in-directory-p file nl-llm-server-static-directory) (file-readable-p file))
            (list 200 (with-temp-buffer (insert-file-contents-literally file) (buffer-string)) "application/octet-stream")
          (list 404 (cdr (nl-llm-server--error 404 "Not found" "not_found_error")) nil))))
     (t (list 404 (cdr (nl-llm-server--error
                        404 "File Not Found" 404 "not_found_error")) nil)))))

(defun nl-llm-server--cors-origin (origin)
  "Return the response allow-origin value for ORIGIN, or nil when disallowed."
  (when (and nl-llm-server-cors origin (not (string-empty-p origin)))
    (let ((allowed nl-llm-server-cors-origins))
      (cond
       ((equal allowed "*") (if nl-llm-server-cors-credentials origin "*"))
       ((equal allowed "localhost") nil)
       ((member origin (mapcar #'string-trim (split-string (or allowed "") "," t)))
        origin)))))

(defun nl-llm-server--connection-loopback-p (process)
  "Whether PROCESS accepted the request on a loopback local address."
  (let ((address (condition-case nil (process-contact process :local)
                   (error nil))))
    (cond
     ((and (vectorp address) (= (length address) 5))
      (= (aref address 0) 127))
     ((and (vectorp address) (= (length address) 17))
      (and (= (aref address 15) 0) (= (aref address 16) 1)
           (cl-loop for index below 15 always (= (aref address index) 0))))
     (t (member nl-llm-server-host '("127.0.0.1" "localhost" "::1"))))))

(defun nl-llm-server--cors-host-allowed (allowed host &optional process)
  "Whether request HOST is valid for ALLOWED origins on PROCESS."
  (let ((host (downcase (or host ""))))
    (or (and process (not (nl-llm-server--connection-loopback-p process)))
        (and (null process)
             (not (member nl-llm-server-host '("127.0.0.1" "localhost" "::1"))))
        (string-match-p
         "\\`\\(?:localhost\\|127\\(?:\\.[0-9]+\\)\\{1,3\\}\\|0\\.0\\.0\\.0\\|\\[::1\\]\\|\\[::\\]\\)\\(?::[0-9]+\\)?\\'"
         host)
        (and (not (equal allowed "localhost"))
             (cl-some
              (lambda (entry)
                (let ((origin-host (cadr (split-string (string-trim entry) "://"))))
                  (and origin-host (equal (downcase origin-host) host))))
              (split-string (or allowed "") "," t))))))

(defun nl-llm-server--cors-request-allowed-p (method path headers &optional process)
  "Apply b13726 origin and DNS-rebinding checks to request HEADERS."
  (let* ((allowed nl-llm-server-cors-origins)
         (origin (nl-llm-http--header-value headers "origin"))
         (host (nl-llm-http--header-value headers "host"))
         (site (nl-llm-http--header-value headers "sec-fetch-site"))
         (mode (nl-llm-http--header-value headers "sec-fetch-mode"))
         (origin-host (and origin (cadr (split-string origin "://"))))
         (frontend (member path '("/" "/index.html"))))
    (or (not nl-llm-server-cors)
        (equal allowed "*")
        (equal method "OPTIONS")
        (and (not (equal method "OPTIONS"))
             (nl-llm-server--cors-host-allowed allowed host process)
             (if (and origin (not (string-empty-p origin)))
                 (or (equal (downcase (or origin-host "")) (downcase (or host "")))
                     (and (not (equal allowed "localhost"))
                          (member origin
                                  (mapcar #'string-trim
                                          (split-string (or allowed "") "," t)))))
               (or (not (member site '("cross-site" "same-site")))
                   (and (equal method "GET") (equal mode "navigate") frontend)))))))

(defun nl-llm-server--serve (process)
  "Process complete requests accumulated on PROCESS."
  (let ((buffer (or (process-get process 'nl-llm-buffer) ""))
        (request nil) (deferred nil))
    (while (and (not deferred) (process-live-p process)
                (setq request
                 (condition-case nil
                     (nl-llm-http-parse buffer)
                   (nl-llm-http-error
                    (process-send-string
                     process
                     (concat "HTTP/1.1 400 Bad Request\r\n"
                             "Server: llama.cpp\r\nConnection: close\r\n"
                             "Content-Length: 0\r\n\r\n"))
                    (delete-process process)
                    nil))))
      (let ((request-wire (substring buffer 0 (nth 5 request))))
        (setq buffer (substring buffer (nth 5 request)))
        (if (process-get process 'nl-llm-retry-request)
            (process-put process 'nl-llm-retry-request nil)
          (cl-incf nl-llm-server-requests))
        (process-put process 'nl-llm-buffer buffer)
        (process-put process 'nl-llm-busy t)
        (unwind-protect
       (let* ((nl-llm-server--wire-request-p t)
              (nl-llm-server--active-process process)
              (parse-failed nil)
             (body (if (not (equal (nth 0 request) "POST")) nil
                     (condition-case nil
                         (nl-llm-server--parse-json (nth 4 request))
                       (error (setq parse-failed t) nil))))
             (nl-llm-server--active-stream-id
              (when (and (equal (nth 0 request) "POST")
                         (equal (nth 1 request) "/v1/chat/completions")
                         (nl-llm-server--json-true-p
                          (plist-get body :stream)))
                (let ((id (nl-llm-http--header-value (nth 3 request)
                                                     "x-conversation-id")))
                  (unless (or (null id) (string-empty-p id))
                    (remhash id nl-llm-server-stream-cancelled)
                    id))))
             (route-result
              (catch 'nl-llm-server-defer-generation
                (list :route
                      (if parse-failed
                          (list 400
                                (list :error
                                      (list :code 400
                                            :message (nl-llm-server--json-parse-error-message
                                                      (nth 4 request))
                                            :type "invalid_request_error")) nil)
                        (if (nl-llm-server--cors-request-allowed-p
                             (nth 0 request) (nth 1 request) (nth 3 request) process)
                            (nl-llm-server--route (nth 0 request) (nth 1 request)
                                                  body (nth 3 request))
                          (list 403
                                (list :error
                                      (list :message "Cross-origin request not allowed (see --cors-origins)"
                                            :type "permission_error" :code 403)) nil))))))
             (defer-p (eq (car route-result) :deferred))
             (route (unless defer-p (cadr route-result)))
             (payload (nth 1 route)) (encoded (if (stringp payload) payload (nl-llm-server--json payload)))
             (origin (nl-llm-http--header-value (nth 3 request) "origin"))
             (allow-origin (nl-llm-server--cors-origin origin))
             (extra (append
                     (when nl-llm-server-cors
                       (append
                       (when allow-origin
                         `(("Access-Control-Allow-Origin" . ,allow-origin)))
                       (when (equal (nth 0 request) "OPTIONS")
                         `(("Access-Control-Allow-Credentials" . ,(if nl-llm-server-cors-credentials "true" "false"))
                           ("Access-Control-Allow-Headers" . ,nl-llm-server-cors-headers)
                           ("Access-Control-Allow-Methods" . ,nl-llm-server-cors-methods)))))
                     (and route (nth 3 route)))))
        (when defer-p
          (setq deferred t
                buffer (concat request-wire buffer))
          (process-put process 'nl-llm-slot-ticket (cadr route-result))
          (process-put process 'nl-llm-retry-request t))
        (when (and route (process-live-p process))
          (let ((follow (nth 4 route)))
            (if follow
                (nl-llm-server--stream-reader-open
                 process (plist-get follow :stream-follow)
                 (plist-get follow :offset) encoded extra)
              (process-send-string process
                                   (nl-llm-http-response (nth 0 route) encoded
                                                        (nth 2 route) extra))
              (when (equal (nl-llm-http--header-value (nth 3 request) "connection") "close")
                (delete-process process))))))
        (process-put process 'nl-llm-busy nil)
        (if deferred
            (process-put process 'nl-llm-buffer buffer)
          (setq buffer (or (process-get process 'nl-llm-buffer) "")))))
    (process-put process 'nl-llm-buffer buffer))))

(defun nl-llm-server--timeout (process)
  "Close idle PROCESS after its configured timeout."
  (when (process-live-p process) (delete-process process)))

(defun nl-llm-server--sentinel (process _event)
  "Cancel PROCESS timers after its connection closes."
  (let ((timer (process-get process 'nl-llm-timeout-timer)))
    (when (timerp timer) (cancel-timer timer)))
  (let ((ticket (process-get process 'nl-llm-slot-ticket)))
    (when ticket
      (nl-llm-server--slot-cancel ticket)
      (process-put process 'nl-llm-slot-ticket nil)))
  (let* ((reader (process-get process 'nl-llm-stream-reader))
         (session (and reader
                       (gethash (aref reader 0)
                                nl-llm-server-stream-sessions))))
    (when session
      (setq session (plist-put session :readers
                               (delq process (plist-get session :readers))))
      (puthash (aref reader 0) session nl-llm-server-stream-sessions)))
  (process-put process 'nl-llm-timeout-timer nil))

(defun nl-llm-server--filter (process data)
  "Append DATA and serve complete requests on PROCESS."
  (when (and (numberp nl-llm-server-connection-timeout)
             (> nl-llm-server-connection-timeout 0))
    (let ((timer (process-get process 'nl-llm-timeout-timer)))
      (when (timerp timer) (cancel-timer timer)))
    (process-put process 'nl-llm-timeout-timer
                 (run-at-time nl-llm-server-connection-timeout nil
                              #'nl-llm-server--timeout process))
    (set-process-sentinel process #'nl-llm-server--sentinel))
  (unless (process-get process 'nl-llm-stream-reader)
    (process-put process 'nl-llm-buffer
                 (concat (or (process-get process 'nl-llm-buffer) "") data))
    (unless (process-get process 'nl-llm-busy)
      (condition-case error-data
          (nl-llm-server--serve process)
        (error
         ;; A malformed JSON value must never escape a process filter.  Keep
         ;; the listening process alive and return the server's JSON error.
         (when (process-live-p process)
           (condition-case nil
               (process-send-string
                process
                (nl-llm-http-response
                 500
                 (nl-llm-server--json
                  (cdr (nl-llm-server--error
                        500 (error-message-string error-data) 500 "server_error")))))
             (error nil))
           (delete-process process)))))))

(defun nl-llm-server-start (&optional port backend socket-path)
  "Start the HTTP server on PORT using BACKEND and return its process.
When SOCKET-PATH is non-nil, listen on that local socket instead."
  (interactive "P")
  (setq nl-llm-server-backend (or backend nl-llm-server-backend (nl-llm-server-test-backend))
        nl-llm-server-start-time (float-time)
        nl-llm-server-metrics-state (make-hash-table :test #'eq)
        nl-llm-server-prompt-cache (make-hash-table :test #'equal)
        nl-llm-server-prompt-cache-order nil
        nl-llm-server-stream-sessions (make-hash-table :test #'equal)
        nl-llm-server-stream-jobs (make-hash-table :test #'equal)
        nl-llm-server-stream-cancelled (make-hash-table :test #'equal)
        nl-llm-server--slot-queues (make-hash-table :test #'eq)
        nl-llm-server--generation-jobs nil)
  (when (timerp nl-llm-server-stream-gc-timer)
    (cancel-timer nl-llm-server-stream-gc-timer))
  (setq nl-llm-server-stream-gc-timer
        (run-at-time 60 60 #'nl-llm-server--stream-gc))
  (setq nl-llm-server-socket-path socket-path)
  (setq nl-llm-server-process
        (if socket-path
            (make-network-process :name "nl-llm-server" :server t
                                  :service socket-path :family 'local :coding 'binary
                                  :noquery t :filter #'nl-llm-server--filter)
          (make-network-process :name "nl-llm-server" :server t :host nl-llm-server-host
                                :service (or port 8080) :family 'ipv4 :coding 'binary
                                :noquery t :filter #'nl-llm-server--filter)))
  nl-llm-server-process)

(defun nl-llm-server-stop ()
  "Stop the current HTTP server."
  (interactive)
  (when (process-live-p nl-llm-server-process) (delete-process nl-llm-server-process))
  (when (timerp nl-llm-server-stream-gc-timer)
    (cancel-timer nl-llm-server-stream-gc-timer))
  (setq nl-llm-server-stream-gc-timer nil)
  (maphash (lambda (id _session)
             (nl-llm-server--stream-finish-readers id))
           nl-llm-server-stream-sessions)
  (when (and nl-llm-server-socket-path (file-exists-p nl-llm-server-socket-path))
    (delete-file nl-llm-server-socket-path))
  (setq nl-llm-server-process nil nl-llm-server-socket-path nil))

(provide 'nl-llm-server)
;;; nl-llm-server.el ends here

;;; server-test.el --- HTTP and backend smoke tests -*- lexical-binding: t; -*-

(require 'ert)
(require 'nl-llm-server)

(defconst nl-llm-server-test--directory
  (file-name-directory (or load-file-name buffer-file-name))
  "Directory containing the server tests.")

(defun nl-llm-server-test--canonical-json (value)
  "Return VALUE with JSON object keys sorted recursively."
  (cond
   ((and (consp value) (keywordp (car value)))
    (let (entries)
      (while value
        (push (cons (car value) (nl-llm-server-test--canonical-json (cadr value))) entries)
        (setq value (cddr value)))
      (sort entries (lambda (left right)
                      (string< (symbol-name (car left)) (symbol-name (car right)))))))
   ((consp value) (mapcar #'nl-llm-server-test--canonical-json value))
   ((vectorp value) (mapcar #'nl-llm-server-test--canonical-json (append value nil)))
   (t value)))

(defun nl-llm-server-test--http-request (port fixture)
  "Send one FIXTURE request to local PORT and return status and JSON body."
  (let* ((headers (plist-get fixture :headers))
         (host-value (plist-get headers :Host))
         (body (or (plist-get fixture :raw-body) ""))
         (header-text (mapconcat
                       (lambda (tail)
                         (format "%s: %s\r\n" (substring (symbol-name (car tail)) 1)
                                 (cadr tail)))
                       (let (pairs)
                         (while headers
                           (push headers pairs)
                           (setq headers (cddr headers)))
                         (nreverse pairs)) ""))
         (client (make-network-process :name "nl-llm-server-test-client"
                                       :host "127.0.0.1" :service port
                                       :coding 'binary :noquery t))
         (reply ""))
    (unwind-protect
        (progn
          (set-process-filter client (lambda (_process data)
                                       (setq reply (concat reply data))))
          (process-send-string
           client (format "%s %s HTTP/1.1\r\n%s%sContent-Length: %d\r\n\r\n%s"
                          (plist-get fixture :method) (plist-get fixture :path)
                          (if host-value (format "Host: %s\r\n" host-value)
                            (format "Host: 127.0.0.1:%d\r\n" port))
                          header-text (string-bytes body) body))
          (let ((deadline (+ (float-time) 2)) end size)
            (while (and (< (float-time) deadline)
                        (or (not end) (not size) (< (- (length reply) end) size)))
              (setq end (string-match "\r\n\r\n" reply))
              (when end
                (let ((case-fold-search t))
                  (when (string-match "content-length: \\([0-9]+\\)" reply)
                    (setq size (string-to-number (match-string 1 reply)))))
                (setq end (+ end 4)))
              (accept-process-output client 0.02))
            (unless (and end size (>= (- (length reply) end) size))
              (error "Timed out waiting for HTTP response to %s" (plist-get fixture :path)))
            (let* ((status-line (car (split-string reply "\r\n")))
                   (status (string-to-number (nth 1 (split-string status-line " +" t))))
                   (payload-text (substring reply end (+ end size)))
                   (payload (if (or (= size 0)
                                    (not (string-match-p "content-type: application/json"
                                                         (downcase reply))))
                                payload-text
                              (json-parse-string payload-text
                                                 :object-type 'plist :array-type 'list)))
                   (response-headers (substring reply 0 (- end 4))))
              (list status payload response-headers))))
      (when (process-live-p client) (delete-process client)))))

(ert-deftest nl-llm-server-http-content-length ()
  (let ((request (nl-llm-http-parse "POST /health HTTP/1.1\r\nContent-Length: 2\r\n\r\nok")))
    (should (equal (nth 0 request) "POST"))
    (should (equal (nth 4 request) "ok"))))

(ert-deftest nl-llm-server-http-unsupported-status-phrase ()
  (should (string-prefix-p "HTTP/1.1 501 Not Implemented\r\n"
                           (nl-llm-http-response 501 "{}"))))

(ert-deftest nl-llm-server-malformed-json-is-a-client-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (server (nl-llm-server-start 0))
         (port (process-contact server :service)))
    (unwind-protect
        (let* ((reply (nl-llm-server-test--http-request
                       port '(:method "POST" :path "/tokenize"
                              :raw-body "{\"content\":")))
               (error-object (plist-get (cadr reply) :error)))
          (should (= (car reply) 400))
          (should (equal (plist-get error-object :type)
                         "invalid_request_error")))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-messages-generates-content-and-usage ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:messages ((:role "user" :content "hello"))) nil))
         (payload (nth 1 route)))
    (should (= (car route) 200))
    (should (equal (plist-get payload :type) "message"))
    (should (equal (plist-get payload :model) "test-model"))
    (should (equal (plist-get (aref (plist-get payload :content) 0) :text)
                   "ok"))
    (should (= (plist-get (plist-get payload :usage) :output_tokens) 2))
    (should (> (plist-get (plist-get payload :usage) :input_tokens) 0))))

(ert-deftest nl-llm-server-chat-logprobs-use-backend-probabilities ()
  (let* ((backend (nl-llm-server-test-backend 1))
         (nl-llm-server-backend
          (plist-put backend :generate
                     (lambda (_ids _parameters callback)
                       (funcall callback
                                120 "x"
                                '(:prob 0.5
                                  :top ((:id 121 :piece "y" :prob 0.25))))
                       (list :stop-reason "stop" :predicted-ms 0.0))))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages ((:role "user" :content "hello"))
                   :logprobs t :top_logprobs 1 :max_tokens 1) nil))
         (choice (aref (plist-get (cadr route) :choices) 0))
         (logprobs (plist-get choice :logprobs))
         (entry (aref (plist-get logprobs :content) 0))
         (top (aref (plist-get entry :top_logprobs) 0)))
    (should (= (car route) 200))
    (should (equal (plist-get entry :token) "x"))
    (should (equal (plist-get entry :bytes) [120]))
    (should (= (plist-get entry :logprob) (log 0.5)))
    (should (equal (plist-get top :token) "y"))
    (should (= (plist-get top :logprob) (log 0.25)))))

(ert-deftest nl-llm-server-completion-stream-emits-token-final-and-done ()
  (let* ((backend (nl-llm-server-test-backend 1))
         (nl-llm-server-backend
          (plist-put backend :generate
                     (lambda (_ids _parameters callback)
                       (funcall callback 65 "A" nil)
                       (funcall callback 66 "B" nil)
                       (list :stop-reason "limit" :prompt-ms 0.0
                             :predicted-ms 0.0))))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:prompt "hi" :max_tokens 2 :stream t
                   :stream_options (:include_usage t)) nil))
         (frames (split-string (nth 1 route) "\n\n" t))
         (first (json-parse-string (substring (nth 0 frames) 6)
                                   :object-type 'plist :array-type 'list))
         (second (json-parse-string (substring (nth 1 frames) 6)
                                    :object-type 'plist :array-type 'list))
         (final (json-parse-string (substring (nth 2 frames) 6)
                                   :object-type 'plist :array-type 'list)))
    (should (= (car route) 200))
    (should (equal (nth 3 frames) "data: [DONE]"))
    (should (equal (plist-get (car (plist-get first :choices)) :text) "A"))
    (should (equal (plist-get (car (plist-get second :choices)) :text) "B"))
    (should (equal (plist-get (car (plist-get final :choices)) :finish_reason)
                   "length"))
    (should (= (plist-get (plist-get final :usage) :completion_tokens) 2))))

(ert-deftest nl-llm-server-responses-stream-emits-message-events ()
  (let* ((backend (nl-llm-server-test-backend 1))
         (nl-llm-server-backend
          (plist-put backend :generate
                     (lambda (_ids _parameters callback)
                       (funcall callback 65 "A" nil)
                       (funcall callback 66 "B" nil)
                       (list :stop-reason "stop" :prompt-ms 0.0
                             :predicted-ms 0.0))))
         (route (nl-llm-server--route
                 "POST" "/v1/responses"
                 '(:input "hi" :max_output_tokens 2 :stream t) nil))
         (frames (split-string (nth 1 route) "\n\n" t))
         (event-names (mapcar (lambda (frame) (substring frame 7
                                                           (string-match "\n" frame)))
                              frames))
         (last-frame (car (last frames)))
         (final (json-parse-string
                 (substring last-frame (+ 6 (string-match "data: " last-frame)))
                 :object-type 'plist :array-type 'list)))
    (should (= (car route) 200))
    (should (equal event-names
                   '("response.created" "response.in_progress"
                     "response.output_item.added" "response.content_part.added"
                     "response.output_text.delta" "response.output_text.delta"
                     "response.output_text.done" "response.content_part.done"
                     "response.output_item.done" "response.completed")))
    (should (equal (plist-get (plist-get final :response) :status) "completed"))
    (should (= (plist-get (plist-get final :timings) :predicted_n) 2))
    (should (equal (plist-get (car (plist-get (plist-get final :response) :output))
                              :content)
                   '((:type "output_text" :text "AB" :annotations nil :logprobs nil))))))

(ert-deftest nl-llm-server-messages-zero-token-response ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:max_tokens 0 :messages ((:role "user" :content "hello"))) nil))
         (payload (nth 1 route)))
    (should (= (car route) 200))
    (should (equal (plist-get payload :content) []))
    (should (equal (plist-get payload :stop_reason) "max_tokens"))
    (should (= (plist-get (plist-get payload :usage) :output_tokens) 0))))

(defun nl-llm-server-test--reference-json (value)
  "Normalize VALUE through JSON before comparing its shape."
  (nl-llm-server-test--canonical-json
   (nl-llm-server--parse-json (nl-llm-server--json-dump value))))

(ert-deftest nl-llm-server-reference-anthropic-conversion-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-anthropic-conversion.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null :false-object :json-false)))
    (dolist (case (plist-get fixture :cases))
      (let* ((body (plist-get case :request))
             (reference (plist-get case :converted))
             (expected-params (list :n_predict 4096))
             (tail reference))
        (while tail
          (unless (eq (car tail) :messages)
            (setq expected-params
                  (plist-put expected-params
                             (nl-llm-server--backend-parameter-key (car tail))
                             (cadr tail))))
          (setq tail (cddr tail)))
        (should (equal (nl-llm-server-test--reference-json
                        (nl-llm-server--anthropic-messages body))
                       (nl-llm-server-test--reference-json
                        (plist-get reference :messages))))
        (should (equal (nl-llm-server-test--reference-json
                        (nl-llm-server--anthropic-generation-params body))
                       (nl-llm-server-test--reference-json expected-params)))))))

(ert-deftest nl-llm-server-messages-sse-event-sequence ()
  (let* ((fixture-path (expand-file-name "fixtures/server-messages-sse.json"
                                         nl-llm-server-test--directory))
         (reference (json-parse-string (with-temp-buffer
                                         (insert-file-contents fixture-path)
                                         (buffer-string))
                                       :object-type 'plist :array-type 'list
                                       :null-object :json-null))
         (nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:stream t :max_tokens 1
                   :messages ((:role "user" :content "hello"))) nil))
         (frames (split-string (nth 1 route) "\n\n" t))
         (events (mapcar (lambda (frame) (car (split-string frame "\n"))) frames))
         (start (json-parse-string
                 (substring (car frames) (length "event: message_start\ndata: "))
                 :object-type 'plist :array-type 'list
                 :null-object :json-null :false-object :json-false))
         (delta (json-parse-string
                 (substring (nth 2 frames) (length "event: content_block_delta\ndata: "))
                 :object-type 'plist :array-type 'list))
         (final (json-parse-string
                 (substring (nth 4 frames) (length "event: message_delta\ndata: "))
                 :object-type 'plist :array-type 'list)))
    (should (= (car route) 200))
    (should (equal (nth 2 route) "text/event-stream"))
    (should (equal (mapcar (lambda (event) (substring event 7)) events)
                   (plist-get reference :events)))
    (should (eq (plist-get (plist-get start :message) :stop_reason)
                (plist-get reference :start_stop_reason)))
    (should (eq (plist-get (plist-get start :message) :stop_sequence)
                (plist-get reference :start_stop_sequence)))
    (should (equal (plist-get (plist-get delta :delta) :text) "o"))
    (should (equal (plist-get (plist-get final :delta) :stop_reason) "max_tokens"))))

(ert-deftest nl-llm-server-reference-anthropic-stop-sequence-sse-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-messages-stop-stream.json"
                                         nl-llm-server-test--directory))
         (reference (json-parse-string (with-temp-buffer
                                         (insert-file-contents fixture-path)
                                         (buffer-string))
                                       :object-type 'plist :array-type 'list))
         (backend (nl-llm-server-test-backend))
         (request '(:stream t :max_tokens 10 :stop_sequences ("2")
                    :extra_params (:seed 42)
                    :messages ((:role "user" :content "hi"))))
         (body nil))
    (setq backend
          (plist-put backend :generate
                     (lambda (_prompt _params callback)
                       (funcall callback 2 "" nil)
                       (list :stop-reason "stop" :stop-sequence "2"
                             :prompt-n 1 :predicted-n 1
                             :prompt-ms 0.0 :predicted-ms 0.0))))
    (let* ((nl-llm-server-backend backend)
           (route (nl-llm-server--route "POST" "/v1/messages" request nil))
           (frames (split-string (nth 1 route) "\n\n" t))
           (events (mapcar (lambda (frame) (car (split-string frame "\n"))) frames))
           (delta-frame (cl-find-if (lambda (frame)
                                      (string-prefix-p "event: message_delta" frame))
                                    frames))
           (delta (json-parse-string
                   (substring delta-frame (length "event: message_delta\ndata: "))
                   :object-type 'plist :array-type 'list)))
      (should (= (car route) 200))
      (should (equal (mapcar (lambda (event) (substring event 7)) events)
                     (plist-get reference :events)))
      (should (equal (plist-get delta :delta) (plist-get reference :delta)))
      (should (equal (plist-get delta :usage) (plist-get reference :usage))))
    (setq body (plist-put (copy-sequence request) :stream nil))
    (let* ((nl-llm-server-backend backend)
           (route (nl-llm-server--route "POST" "/v1/messages" body nil)))
      (should (equal (plist-get (cadr route) :stop_sequence) "2")))))

(ert-deftest nl-llm-server-chat-sse-token-frames ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:stream t :max_tokens 1
                   :messages ((:role "user" :content "hello"))) nil))
         (frames (split-string (nth 1 route) "\n\n" t))
         (first (json-parse-string (substring (nth 0 frames) 6)
                                   :object-type 'plist :array-type 'list))
         (second (json-parse-string (substring (nth 1 frames) 6)
                                    :object-type 'plist :array-type 'list))
         (last (json-parse-string (substring (nth 2 frames) 6)
                                  :object-type 'plist :array-type 'list)))
    (should (= (car route) 200))
    (should (equal (nth 2 route) "text/event-stream"))
    (should (= (length frames) 4))
    (should (equal (plist-get (plist-get (car (plist-get first :choices)) :delta)
                              :role)
                   "assistant"))
    (should (equal (plist-get (plist-get (car (plist-get second :choices)) :delta)
                              :content)
                   "o"))
    (should (equal (plist-get (car (plist-get last :choices)) :finish_reason)
                   "length"))
    (should (string-suffix-p "data: [DONE]\n\n" (nth 1 route)))))

(ert-deftest nl-llm-server-chat-sse-omits-empty-stop-piece ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-chat-stop-stream.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :null-object :json-null :false-object :json-false))
         (backend (nl-llm-server-test-backend))
         (nl-llm-server-backend
          (plist-put backend :generate
                     (lambda (_ids _parameters callback)
                       (funcall callback 7 "" nil)
                       (list :stop-reason "word" :stop-sequence "7"
                             :prompt-n 1 :predicted-n 1
                             :prompt-ms 0.0 :predicted-ms 0.0))))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:stream t :max_tokens 5 :stop ("7")
                   :stream_options (:include_usage t)
                   :messages ((:role "user" :content "hi"))) nil))
         (frames (split-string (nth 1 route) "\n\n" t))
         (events nil))
    (dolist (frame frames)
      (let ((payload (substring frame 6)))
        (if (equal payload "[DONE]")
            (push (list :done t) events)
          (let* ((chunk (json-parse-string
                         payload :object-type 'plist :array-type 'list
                         :null-object :json-null :false-object :json-false))
                 (choices (plist-get chunk :choices)))
            (if (= (length choices) 0)
                (push (list :usage t) events)
              (let ((choice (car choices)))
                (push (list :index (plist-get choice :index)
                            :finish_reason (plist-get choice :finish_reason)
                            :delta (plist-get choice :delta))
                      events)))))))
    (should (= (car route) 200))
    (should (equal
             (nl-llm-server-test--canonical-json (nreverse events))
             (nl-llm-server-test--canonical-json
              (mapcar (lambda (event)
                        (if (plist-member event :usage)
                            (list :usage t)
                          event))
                      (plist-get fixture :events)))))))

(ert-deftest nl-llm-server-chat-sse-n-choices-and-usage-frame ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-chat-stream-n.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :null-object :json-null :false-object :json-false))
         (nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:stream t :n 2 :max_tokens 1
                   :stream_options (:include_usage t)
                   :messages ((:role "user" :content "hello"))) nil))
         (stream (nth 1 route))
         (frames (split-string stream "\n\n" t)) events)
    (should (= (car route) 200))
    (dolist (frame frames)
      (let ((payload (substring frame 6)))
        (if (equal payload "[DONE]")
            (push (list :done t) events)
          (let* ((chunk (json-parse-string
                         payload :object-type 'plist :array-type 'list
                         :null-object :json-null :false-object :json-false))
                 (choices (plist-get chunk :choices)))
            (if (null choices)
                (push (list :usage (plist-get chunk :usage)) events)
              (let* ((choice (car choices))
                     (delta (plist-get choice :delta))
                     (keys nil) (tail delta))
                (while tail
                  (push (substring (symbol-name (car tail)) 1) keys)
                  (setq tail (cddr tail)))
                (push (append
                       (list :index (plist-get choice :index)
                             :finish_reason (plist-get choice :finish_reason)
                             :delta_keys (vconcat (sort keys #'string<)))
                       (when (plist-member delta :role)
                         (list :role (plist-get delta :role))))
                      events)))))))
    (should (equal (nl-llm-server-test--canonical-json (nreverse events))
                   (nl-llm-server-test--canonical-json
                    (plist-get fixture :events))))))

(ert-deftest nl-llm-server-chat-sse-logprobs-fixture ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-chat-stream-logprobs.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :null-object :json-null :false-object :json-false))
         (backend (nl-llm-server-test-backend 123))
         (nl-llm-server-backend
          (plist-put backend :generate
                     (lambda (_ids _params callback)
                       (funcall callback 111 "o"
                                '(:prob 0.5
                                  :top ((:id 66 :piece "B" :prob 0.25))))
                       (list :stop-reason "limit" :predicted-ms 0.0))))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:stream t :max_tokens 1 :logprobs t :top_logprobs 1
                   :messages ((:role "user" :content "hello"))) nil))
         (frames (split-string (nth 1 route) "\n\n" t)) events)
    (dolist (frame frames)
      (let ((payload (substring frame 6)))
        (if (equal payload "[DONE]")
            (push (list :done t) events)
          (let* ((chunk (json-parse-string
                         payload :object-type 'plist :array-type 'list
                         :null-object :json-null :false-object :json-false))
                 (choice (car (plist-get chunk :choices)))
                 (delta (plist-get choice :delta))
                 (tail delta) (delta-keys nil) (entry nil) (top nil)
                 (logprobs (plist-get choice :logprobs)))
            (while tail
              (push (substring (symbol-name (car tail)) 1) delta-keys)
              (setq tail (cddr tail)))
            (when logprobs
              (setq entry (car (plist-get logprobs :content))
                    top (car (plist-get entry :top_logprobs))))
            (let ((event
                   (list :index (plist-get choice :index)
                         :finish_reason (plist-get choice :finish_reason)
                         :delta_keys (vconcat (sort delta-keys #'string<)))))
              (when (plist-member delta :role)
                (setq event (append event (list :role (plist-get delta :role)))))
              (when logprobs
                (setq event
                      (append event
                              (list :logprobs_keys ["content"]
                                    :entry_keys
                                    (vconcat
                                     (sort (mapcar (lambda (key)
                                                     (substring (symbol-name key) 1))
                                                   (let ((keys nil) (tail entry))
                                                     (while tail
                                                       (push (car tail) keys)
                                                       (setq tail (cddr tail)))
                                                     keys)) #'string<))
                                    :top_entry_keys
                                    (vconcat
                                     (sort (mapcar (lambda (key)
                                                     (substring (symbol-name key) 1))
                                                   (let ((keys nil) (tail top))
                                                     (while tail
                                                       (push (car tail) keys)
                                                       (setq tail (cddr tail)))
                                                     keys)) #'string<))))))
              (push event events))))))
    (should (= (car route) 200))
    (should (equal (nl-llm-server-test--canonical-json (nreverse events))
                   (nl-llm-server-test--canonical-json
                    (plist-get fixture :events))))))

(ert-deftest nl-llm-server-completion-sse-n-logprobs-fixture ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-completion-stream-n.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :null-object :json-null :false-object :json-false))
         (backend (nl-llm-server-test-backend 123))
         (nl-llm-server-backend
          (plist-put backend :generate
                     (lambda (_ids _params callback)
                       (funcall callback 111 "o"
                                '(:prob 0.5
                                  :top ((:id 66 :piece "B" :prob 0.25))))
                       (list :stop-reason "limit" :predicted-ms 0.0))))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:prompt "hello" :stream t :n 2 :max_tokens 1 :logprobs 1
                   :stream_options (:include_usage t)) nil))
         (frames (split-string (nth 1 route) "\n\n" t)) events)
    (dolist (frame frames)
      (let ((payload (substring frame 6)))
        (if (equal payload "[DONE]")
            (push (list :done t) events)
          (let* ((chunk (json-parse-string
                         payload :object-type 'plist :array-type 'list
                         :null-object :json-null :false-object :json-false))
                 (choices (plist-get chunk :choices)))
            (if (null choices)
                (let ((usage (plist-get chunk :usage)) (keys nil) (tail nil))
                  (setq tail usage)
                  (while tail
                    (push (substring (symbol-name (car tail)) 1) keys)
                    (setq tail (cddr tail)))
                  (push (list :usage_keys (vconcat (sort keys #'string<))
                              :completion_tokens (plist-get usage :completion_tokens))
                        events))
              (let* ((choice (car choices))
                     (logprobs (plist-get choice :logprobs))
                     (entry (and logprobs (not (eq logprobs :json-null))
                                 (car (plist-get logprobs :content))))
                     (top (and entry (car (plist-get entry :top_logprobs))))
                     (event (list :index (plist-get choice :index)
                                  :finish_reason (plist-get choice :finish_reason)
                                  :text_empty (if (string-empty-p
                                                   (plist-get choice :text))
                                                  t :json-false)
                                  :logprobs_null (if (or (null logprobs)
                                                        (eq logprobs :json-null))
                                                     t :json-false))))
                (when entry
                  (let ((entry-keys nil) (entry-tail entry)
                        (top-keys nil) (top-tail top))
                    (while entry-tail
                      (push (substring (symbol-name (car entry-tail)) 1) entry-keys)
                      (setq entry-tail (cddr entry-tail)))
                    (while top-tail
                      (push (substring (symbol-name (car top-tail)) 1) top-keys)
                      (setq top-tail (cddr top-tail)))
                    (setq event (append event
                                        (list :entry_keys
                                              (vconcat (sort entry-keys #'string<))
                                              :top_entry_keys
                                              (vconcat (sort top-keys #'string<)))))))
                (push event events)))))))
    (should (= (car route) 200))
    (should (equal (nl-llm-server-test--canonical-json (nreverse events))
                   (nl-llm-server-test--canonical-json
                    (plist-get fixture :events))))))

(ert-deftest nl-llm-server-completion-n-choices ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:n 2 :prompt "hello") nil))
         (payload (nth 1 route))
         (choices (append (plist-get payload :choices) nil)))
    (should (= (car route) 200))
    (should (= (length choices) 2))
    (should (= (plist-get (car choices) :index) 0))
    (should (= (plist-get (cadr choices) :index) 1))
    (should (equal (plist-get (car choices) :text) "ok"))
    (should (equal (plist-get payload :system_fingerprint) "b1-test"))
    (should (plist-member payload :timings))
    (should (= (plist-get (plist-get (plist-get payload :usage)
                                     :prompt_tokens_details)
                             :cached_tokens)
               0))
    (should (= (plist-get (plist-get payload :usage) :completion_tokens) 4))))

(ert-deftest nl-llm-server-reference-completion-logprobs-types ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name
                       "fixtures/server-completion-logprobs-types.json"
                       nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'array
                   :null-object :json-null :false-object :json-false))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case (append (plist-get fixture :cases) nil))
      (let* ((raw-value (plist-get case :value))
             (value (if (equal (plist-get case :kind) "object")
                        '(:json-object t) raw-value))
             (route (nl-llm-server--route
                     "POST" "/v1/completions"
                     (list :prompt "" :logprobs value) nil)))
        (should (= (car route) (plist-get case :status)))
        (unless (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json
                        (plist-get case :body)))
          (ert-fail (format "logprobs=%S: got %S, expected %S"
                            value (cadr route) (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-completion-fractional-logprobs-counts ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name
                       "fixtures/server-completion-logprobs-counts.json"
                       nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (setq nl-llm-server-backend
          (plist-put nl-llm-server-backend :generate
                     (lambda (_ids _params callback)
                       (funcall callback
                                111 "o"
                                '(:prob -0.5
                                  :top [(:id 65 :piece "A" :prob -0.7)
                                        (:id 66 :piece "B" :prob -0.8)
                                        (:id 67 :piece "C" :prob -0.9)]))
                       (list :stop-reason "limit" :predicted-ms 0.0))))
    (dolist (case (plist-get fixture :cases))
      (let* ((route (nl-llm-server--route
                     "POST" "/v1/completions"
                     (list :prompt "x" :max_tokens 1
                           :logprobs (plist-get case :requested)) nil))
             (choices (plist-get (cadr route) :choices))
             (content (plist-get (plist-get (aref choices 0) :logprobs) :content)))
        (should (= (car route) (plist-get case :status)))
        (should (= (length content) 1))
        (should (= (length (plist-get (aref content 0) :top_logprobs))
                   (car (plist-get case :top_counts))))))))

(ert-deftest nl-llm-server-reference-chat-fractional-top-logprobs-counts ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-chat-top-logprobs-counts.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend 123)))
    (setq nl-llm-server-backend
          (plist-put nl-llm-server-backend :generate
                     (lambda (_ids _params callback)
                       (funcall callback
                                111 "o"
                                '(:prob -0.5
                                  :top [(:id 65 :piece "A" :prob -0.7)
                                        (:id 66 :piece "B" :prob -0.8)
                                        (:id 67 :piece "C" :prob -0.9)]))
                       (list :stop-reason "limit" :predicted-ms 0.0))))
    (dolist (case (plist-get fixture :cases))
      (let* ((stream (plist-get case :stream))
             (route (nl-llm-server--route
                     "POST" "/v1/chat/completions"
                     (list :messages (list (list :role "user" :content "x"))
                           :max_tokens 1 :logprobs t
                           :top_logprobs (plist-get case :requested)
                           :stream stream) nil))
             (counts
              (if stream
                  (let ((frames (split-string (nth 1 route) "\n\n" t)) found)
                    (dolist (frame frames)
                      (when (string-prefix-p "data: {" frame)
                        (let* ((chunk (json-parse-string
                                       (substring frame 6) :object-type 'plist
                                       :array-type 'list))
                               (choice (car (plist-get chunk :choices)))
                               (content (plist-get (plist-get choice :logprobs)
                                                   :content)))
                          (when content
                            (push (length (plist-get (car content) :top_logprobs))
                                  found)))))
                    (nreverse found))
                (let* ((choice (aref (plist-get (cadr route) :choices) 0))
                       (content (plist-get (plist-get choice :logprobs) :content)))
                  (mapcar (lambda (entry)
                            (length (plist-get entry :top_logprobs))) content)))))
        (should (= (car route) (plist-get case :status)))
        (should (equal counts (plist-get case :top_counts)))))))

(ert-deftest nl-llm-server-reference-openai-max-tokens-types ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-max-tokens-types.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'array
                   :null-object :json-null :false-object :json-false))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case (append (plist-get fixture :cases) nil))
      (let* ((raw-value (plist-get case :value))
             (value (if (equal (plist-get case :kind) "object")
                        '(:json-object t) raw-value))
             (body (if (equal (plist-get case :path) "/v1/chat/completions")
                       (list :messages (list (list :role "user" :content "x"))
                             :max_tokens value)
                     (list :prompt "x" :max_tokens value)))
             (route (nl-llm-server--route "POST" (plist-get case :path) body nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json
                        (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-completion-prompt-shapes ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-completion-prompt-shapes.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :null-object :json-null :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend 123)))
    (dolist (case (plist-get fixture :cases))
      (let* ((kind (plist-get case :shape))
             (raw-prompt (plist-get case :prompt))
             (prompt
              (cond ((equal kind "prompt_object")
                     (list :json-object t :prompt_string "xy"))
                    ((equal kind "multimodal_object")
                     (list :json-object t :prompt_string "xy"
                           :multimodal_data (list "")))
                    ((equal kind "empty_object") '(:json-object t))
                    ((equal kind "invalid_member")
                     (list "x" '(:json-object t)))
                    (t raw-prompt)))
             (route (nl-llm-server--route
                     "POST" "/v1/completions"
                     (list :prompt prompt :n 2 :max_tokens 1) nil)))
        (should (= (car route) (plist-get case :status)))
        (if (= (car route) 200)
            (let* ((payload (cadr route))
                   (choices (append (plist-get payload :choices) nil))
                   (usage (plist-get payload :usage))
                   (projection
                    (list :choice_indices
                          (vconcat (mapcar (lambda (choice)
                                             (plist-get choice :index)) choices))
                          :finish_reasons
                          (vconcat (mapcar (lambda (choice)
                                             (plist-get choice :finish_reason)) choices))
                          :text_empty
                          (vconcat (mapcar (lambda (choice)
                                             (string-empty-p (plist-get choice :text)))
                                           choices))
                          :usage (list :prompt_tokens (plist-get usage :prompt_tokens)
                                       :completion_tokens
                                       (plist-get usage :completion_tokens)
                                       :total_tokens (plist-get usage :total_tokens)))))
              (dolist (key '(:choice_indices :finish_reasons :text_empty :usage))
                (should (equal
                         (nl-llm-server-test--canonical-json (plist-get projection key))
                         (nl-llm-server-test--canonical-json (plist-get case key))))))
          (should (equal (nl-llm-server-test--canonical-json (cadr route))
                         (nl-llm-server-test--canonical-json
                          (plist-get case :body)))))))
    (let* ((route (nl-llm-server--route
                   "POST" "/v1/completions"
                   '(:prompt ("x" "y") :n 2 :max_tokens 1 :stream t) nil))
           (frames (split-string (nth 1 route) "\n\n" t)) events)
      (dolist (frame frames)
        (let ((payload (substring frame 6)))
          (if (equal payload "[DONE]")
              (push (list :done t) events)
            (let* ((chunk (json-parse-string
                           payload :object-type 'plist :array-type 'list
                           :null-object :json-null :false-object nil))
                   (choice (car (plist-get chunk :choices)))
                   (usage (plist-get chunk :usage))
                   (keys nil) (tail usage))
              (while tail
                (push (substring (symbol-name (car tail)) 1) keys)
                (setq tail (cddr tail)))
              (push (list :index (plist-get choice :index)
                          :finish_reason (plist-get choice :finish_reason)
                          :text_empty (string-empty-p (plist-get choice :text))
                          :usage_keys (vconcat (sort keys #'string<))
                          :completion_tokens (or (plist-get usage :completion_tokens)
                                                 :json-null))
                    events)))))
      (should (= (car route) 200))
      (should (equal (nl-llm-server-test--canonical-json (nreverse events))
                     (nl-llm-server-test--canonical-json
                      (plist-get fixture :stream_events)))))))

(ert-deftest nl-llm-server-reference-completion-prompt-random-shapes ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-completion-prompt-random.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :null-object :json-null :false-object :json-false))
         (nl-llm-server-backend (nl-llm-server-test-backend 123)))
    (dolist (case (plist-get fixture :cases))
      (let* ((prompt
              (nl-llm-server--json-normalize
               (json-parse-string (plist-get case :prompt_json)
                                  :object-type 'hash-table :array-type 'list
                                  :null-object :json-null :false-object :json-false)))
             (route (nl-llm-server--route
                     "POST" "/v1/completions"
                     (list :prompt prompt :n (plist-get case :n)
                           :max_tokens 1) nil)))
        (should (= (car route) (plist-get case :status)))
        (if (= (car route) 200)
            (let* ((payload (cadr route))
                   (choices (append (plist-get payload :choices) nil))
                   (projection
                    (list :choice_indices
                          (vconcat (mapcar (lambda (choice)
                                             (plist-get choice :index)) choices))
                          :finish_reasons
                          (vconcat (mapcar (lambda (choice)
                                             (plist-get choice :finish_reason)) choices))
                          :completion_tokens
                          (plist-get (plist-get payload :usage) :completion_tokens))))
              (dolist (key '(:choice_indices :finish_reasons :completion_tokens))
                (unless (equal
                         (nl-llm-server-test--canonical-json (plist-get projection key))
                         (nl-llm-server-test--canonical-json (plist-get case key)))
                  (ert-fail (format "seed=%s shape=%s key=%s got=%S expected=%S"
                                    (plist-get case :seed) (plist-get case :shape) key
                                    (plist-get projection key) (plist-get case key))))))
          (unless (equal (nl-llm-server-test--canonical-json (cadr route))
                         (nl-llm-server-test--canonical-json
                          (plist-get case :body)))
            (ert-fail (format "seed=%s shape=%s prompt=%s got=%S expected=%S"
                              (plist-get case :seed) (plist-get case :shape)
                              (plist-get case :prompt_json) (cadr route)
                              (plist-get case :body)))))))))

(ert-deftest nl-llm-server-openai-max-tokens-reaches-backend ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:max_tokens 1 :prompt "hello") nil))
         (payload (nth 1 route)))
    (should (= (car route) 200))
    (should (equal (plist-get (car (append (plist-get payload :choices) nil)) :text)
                   "o"))
    (should (= (plist-get (plist-get payload :usage) :completion_tokens) 1)))
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:max_tokens 0 :prompt "hello") nil))
         (payload (nth 1 route)))
    (should (= (car route) 200))
    (should (equal (plist-get (car (append (plist-get payload :choices) nil)) :text) ""))
    (should (= (plist-get (plist-get payload :usage) :completion_tokens) 0))))

(ert-deftest nl-llm-server-completion-n-reference-limits ()
  (let* ((fixture-path (expand-file-name "fixtures/server-completion-n.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                       :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend 123)))
    (setq nl-llm-server-backend
          (plist-put nl-llm-server-backend :model-info
                     (lambda () (list :id "test-model" :n-slots 1))))
    (dolist (case fixture)
      (let* ((request (plist-get case :request))
             (route (nl-llm-server--route
                     "POST" "/v1/completions"
                     (list :n (plist-get request :n)
                           :prompt (plist-get request :prompt)) nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (nth 1 route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-http-invalid-framing ()
  (dolist (wire '("POST / HTTP/1.1\r\nContent-Length: nope\r\n\r\n"
                  "POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n"
                  "POST / HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 2\r\n\r\n{}"
                  "POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n"
                  "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n"
                  "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\n0\r\n\r\n"
                  "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}xx0\r\n\r\n"))
    (should-error (nl-llm-http-parse wire) :type 'nl-llm-http-error)))

(ert-deftest nl-llm-server-http-identical-content-lengths ()
  (let ((request (nl-llm-http-parse
                  "POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}")))
    (should (equal (nth 4 request) "{}"))))

(ert-deftest nl-llm-server-http-conflicting-lengths-response ()
  (let* ((fixture-path (expand-file-name "fixtures/server-malformed-http.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (expected (concat (format "HTTP/1.1 %d Bad Request\r\n"
                                   (plist-get fixture :status))
                           (let ((headers (plist-get fixture :headers)) parts)
                             (while headers
                               (push (format "%s: %s\r\n"
                                             (substring (symbol-name (car headers)) 1)
                                             (cadr headers)) parts)
                               (setq headers (cddr headers)))
                             (apply #'concat (nreverse parts)))
                           "\r\n" (plist-get fixture :body)))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (server (nl-llm-server-start 0))
         (client (make-network-process :name "nl-llm-conflicting-length-test-client"
                                       :host "127.0.0.1"
                                       :service (process-contact server :service)
                                       :coding 'binary :noquery t))
         (reply ""))
    (unwind-protect
        (progn
          (set-process-filter client (lambda (_process data)
                                       (setq reply (concat reply data))))
          (process-send-string
           client (concat "POST /tokenize HTTP/1.1\r\nHost: local\r\n"
                          "Content-Length: 0\r\nContent-Length: 2\r\n\r\n{}"))
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (not (string-match-p "Content-Length: 0" reply)))
              (accept-process-output client 0.02)))
          (should (equal reply expected)))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-http-malformed-request-closes-connection ()
  (let* ((fixture-path (expand-file-name "fixtures/server-malformed-http.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null))
         (expected (concat (format "HTTP/1.1 %d Bad Request\r\n"
                                   (plist-get fixture :status))
                           (let ((headers (plist-get fixture :headers)) parts)
                             (while headers
                               (push (format "%s: %s\r\n"
                                             (substring (symbol-name (car headers)) 1)
                                             (cadr headers)) parts)
                               (setq headers (cddr headers)))
                             (apply #'concat (nreverse parts)))
                           "\r\n" (plist-get fixture :body)))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (server (nl-llm-server-start 0))
         (client (make-network-process :name "nl-llm-bad-request-test-client"
                                       :host "127.0.0.1"
                                       :service (process-contact server :service)
                                       :coding 'binary :noquery t))
         (reply ""))
    (unwind-protect
        (progn
          (set-process-filter client (lambda (_process data)
                                       (setq reply (concat reply data))))
          (process-send-string client (concat (plist-get fixture :request) "\r\n\r\n"))
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (not (string-match-p "Content-Length: 0" reply)))
              (accept-process-output client 0.02)))
          (should (equal reply expected)))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-http-chunked ()
  (let ((request (nl-llm-http-parse "POST /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n\r\n")))
    (should (equal (nth 4 request) "ok"))))

(ert-deftest nl-llm-server-http-chunked-trailers ()
  (let* ((buffer (concat "POST /tokenize HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                         "2\r\n{}\r\n0\r\nX-Probe: yes\r\n\r\n"
                         "GET /health HTTP/1.1\r\nHost: local\r\n\r\n"))
         (request (nl-llm-http-parse buffer)))
    (should (equal (nth 4 request) "{}"))
    (should (equal (substring buffer (nth 5 request))
                   "GET /health HTTP/1.1\r\nHost: local\r\n\r\n"))))

(ert-deftest nl-llm-server-http-keep-alive-requests ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key nil)
         (server (nl-llm-server-start 0))
         (client (make-network-process :name "nl-llm-keep-alive-test-client"
                                       :host "127.0.0.1"
                                       :service (process-contact server :service)
                                       :coding 'binary :noquery t))
         (reply ""))
    (unwind-protect
        (progn
          (set-process-filter client (lambda (_process data)
                                       (setq reply (concat reply data))))
          (process-send-string client "GET /health HTTP/1.1\r\nHost: local\r\n\r\n")
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (not (string-match-p "HTTP/1.1 200 OK" reply)))
              (accept-process-output client 0.02)))
          (process-send-string client "GET /v1/health HTTP/1.1\r\nHost: local\r\n\r\n")
          (let ((deadline (+ (float-time) 2)) (count 0))
            (while (and (< (float-time) deadline) (< count 2))
              (accept-process-output client 0.02)
              (setq count 0)
              (let ((start 0))
                (while (string-match "HTTP/1.1 200 OK" reply start)
                  (setq count (1+ count) start (match-end 0))))))
          (let ((count 0) (start 0))
            (while (string-match "HTTP/1.1 200 OK" reply start)
              (setq count (1+ count) start (match-end 0)))
            (should (= count 2)))
          (should (string-match-p "Connection: keep-alive" reply)))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-http-incomplete-client-does-not-block-peer ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key nil)
         (server (nl-llm-server-start 0))
         (port (process-contact server :service))
         (slow (make-network-process :name "nl-llm-incomplete-client"
                                     :host "127.0.0.1" :service port
                                     :coding 'binary :noquery t))
         (fast (make-network-process :name "nl-llm-peer-client"
                                     :host "127.0.0.1" :service port
                                     :coding 'binary :noquery t))
         (reply ""))
    (unwind-protect
        (progn
          (set-process-filter fast (lambda (_process data)
                                     (setq reply (concat reply data))))
          (process-send-string slow "POST /completion HTTP/1.1\r\nHost: local\r\nContent-Length: 50\r\n\r\n{")
          (process-send-string fast "GET /health HTTP/1.1\r\nHost: local\r\n\r\n")
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (not (string-match-p "HTTP/1.1 200 OK" reply)))
              (accept-process-output fast 0.02)))
          (should (string-match-p "HTTP/1.1 200 OK" reply))
          (should (string-match-p "\"status\":\"ok\"" reply)))
      (when (process-live-p slow) (delete-process slow))
      (when (process-live-p fast) (delete-process fast))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-backend-completion ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (route (nl-llm-server--route "POST" "/v1/chat/completions" '(:messages nil) nil)))
    (should (= (car route) 200))
    (should (equal (plist-get (aref (plist-get (cadr route) :choices) 0) :finish_reason) "stop"))))

(ert-deftest nl-llm-server-test-backend-can-model-unbounded-generation ()
  (let* ((backend (nl-llm-server-test-backend nil nil t))
         (start (plist-get backend :generate-start))
         (poll (plist-get backend :generate-poll))
         (cancel (plist-get backend :generate-cancel))
         (seen nil)
         (unbounded (funcall start '(1) '(:n_predict -1)
                             (lambda (&rest token) (push token seen))))
         (finite (funcall start '(1) '(:n_predict 1)
                          (lambda (&rest token) (push token seen))))
         (large (funcall start '(1) '(:n_predict 4096)
                         (lambda (&rest token) (push token seen))))
         (empty (funcall start nil '(:n_predict -1)
                         (lambda (&rest token) (push token seen)))))
    (should-not (funcall poll unbounded))
    (should-not (funcall poll large))
    ;; Simulated unbounded output models the tiny reference model's bounded
    ;; context run, which returns within the HTTP fuzz harness's six-second
    ;; deadline instead of leaving every request pending forever.
    (aset unbounded 5 (- (float-time) 0.64))
    (should (plist-get (funcall poll unbounded) :stop-reason))
    (aset large 5 (- (float-time) 9.0))
    (should (plist-get (funcall poll large) :stop-reason))
    (should (plist-get (funcall poll empty) :stop-reason))
    (should (plist-get (funcall poll finite) :stop-reason))
    (should (= (length seen) 3))
    (funcall cancel unbounded)
    (should (aref unbounded 4))))

(ert-deftest nl-llm-server-legacy-completions-alias ()
  (let ((nl-llm-server-backend (nl-llm-server-test-backend))
        (nl-llm-server-api-key "fixture-key"))
    (let ((route (nl-llm-server--route
                  "POST" "/completions" '(:prompt "hello")
                  '(("Authorization" . "Bearer fixture-key")))))
      (should (= (car route) 200))
      (should (stringp (plist-get (cadr route) :content))))))

(ert-deftest nl-llm-server-legacy-chat-completions-alias ()
  (let ((nl-llm-server-backend (nl-llm-server-test-backend))
        (nl-llm-server-api-key "fixture-key"))
    (let ((route (nl-llm-server--route
                  "POST" "/chat/completions" '(:messages nil)
                  '(("Authorization" . "Bearer fixture-key")))))
      (should (= (car route) 200))
      (should (equal (plist-get (cadr route) :object) "chat.completion"))
      (should (= (length (plist-get (cadr route) :choices)) 1)))))

(ert-deftest nl-llm-server-reference-metrics-disabled ()
  (let* ((fixture-path (expand-file-name "fixtures/server-metrics-disabled.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-metrics-enabled nil)
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route
                 "GET" "/metrics" nil
                 '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-metrics-enabled-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-metrics-enabled.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-metrics-enabled t)
         (server (nl-llm-server-start 0)))
    (unwind-protect
        (let* ((port (process-contact server :service))
               (actual (nl-llm-server-test--http-request
                        port '(:method "GET" :path "/metrics")))
               (headers (nth 2 actual)))
          (should (= (car actual) (plist-get fixture :status)))
          (should (equal (cadr actual) (plist-get fixture :body)))
          (should (string-match-p
                   (regexp-quote (concat "Content-Type: "
                                         (plist-get fixture :content_type))) headers))
          (should (string-match-p "Process-Start-Time-Unix: [0-9]+" headers)))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-idle-connection-timeout ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-connection-timeout 0.05)
         (server (nl-llm-server-start 0))
         (client (make-network-process :name "nl-llm-timeout-test-client"
                                       :host "127.0.0.1"
                                       :service (process-contact server :service)
                                       :coding 'binary :noquery t)))
    (unwind-protect
        (progn
          (process-send-string client "GET /health HTTP/1.1\r\nHost: local\r\n")
          (let ((deadline (+ (float-time) 1)))
            (while (and (< (float-time) deadline) (process-live-p client))
              (accept-process-output client 0.02)))
          (should-not (process-live-p client)))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-local-socket ()
  (let* ((socket-path (make-temp-name
                       (expand-file-name "nl-llm-test-" temporary-file-directory)))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key nil)
         (server (nl-llm-server-start nil nil socket-path))
         (client (make-network-process :name "nl-llm-socket-test-client"
                                       :family 'local :service socket-path
                                       :coding 'binary :noquery t))
         (reply ""))
    (unwind-protect
        (progn
          (set-process-filter client (lambda (_process data)
                                       (setq reply (concat reply data))))
          (process-send-string client
                               "GET /health HTTP/1.1\r\nHost: local\r\n\r\n")
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (not (string-match-p "\"status\":\"ok\"" reply)))
              (accept-process-output client 0.02)))
          (should (process-live-p server))
          (should (string-match-p "HTTP/1.1 200 OK" reply))
          (should (string-match-p "\"status\":\"ok\"" reply)))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-reference-health-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-basic.json"
                                         nl-llm-server-test--directory))
         (fixtures (json-parse-string (with-temp-buffer
                                        (insert-file-contents fixture-path)
                                        (buffer-string))
                                      :object-type 'plist :array-type 'list
                                      :null-object nil :false-object nil))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (fixture fixtures)
      (let* ((expected (plist-get fixture :body))
             (created (and (member (plist-get fixture :path) '("/models" "/v1/models"))
                           (plist-get (car (plist-get expected :data)) :created)))
             (props (and (equal (plist-get fixture :path) "/props")
                         (= (plist-get fixture :status) 200) expected))
             (nl-llm-server-backend (nl-llm-server-test-backend created props))
             (fixture-headers (plist-get fixture :headers))
             (headers (cl-loop for tail on fixture-headers by #'cddr
                               collect (cons (substring (symbol-name (car tail)) 1)
                                             (cadr tail))))
             (route (nl-llm-server--route (plist-get fixture :method)
                                          (plist-get fixture :path)
                                          (plist-get fixture :request) headers)))
        (should (= (car route) (plist-get fixture :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json expected)))))))

(ert-deftest nl-llm-server-reference-api-key-headers ()
  (let* ((fixture-path (expand-file-name "fixtures/server-api-key.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let* ((fixture-headers (plist-get case :headers))
             (headers (cl-loop for tail on fixture-headers by #'cddr
                               collect (cons (downcase (substring (symbol-name (car tail)) 1))
                                             (cadr tail))))
             (route (nl-llm-server--route (plist-get case :method)
                                          (plist-get case :path)
                                          (plist-get case :request) headers)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-api-key-list-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-api-key-list.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "first,second"))
    (dolist (case (plist-get fixture :cases))
      (let* ((fixture-headers (plist-get case :headers))
             (headers (cl-loop for tail on fixture-headers by #'cddr
                               collect (cons (downcase (substring (symbol-name (car tail)) 1))
                                             (cadr tail))))
             (route (nl-llm-server--route "GET" "/props" nil headers))
             (expected-error (plist-get case :error)))
        (should (= (car route) (plist-get case :status)))
        (when expected-error
          (should (equal (nl-llm-server-test--canonical-json
                          (plist-get (cadr route) :error))
                         (nl-llm-server-test--canonical-json expected-error))))))))

(ert-deftest nl-llm-server-api-key-list-csv-parser ()
  (should (equal (nl-llm-server--parse-api-key-list
                  "alpha,\"key,with,commas\",\"say \"\"hi\"\"\",mid\"dle")
                 '("alpha" "key,with,commas" "say \"hi\"" "mid\"dle")))
  (should (equal (nl-llm-server--parse-api-key-list "a,,b,")
                 '("a" "" "b" ""))))

(ert-deftest nl-llm-server-reference-api-prefix-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-prefix.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (nl-llm-server-path-prefix "/api"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path) nil
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-static-file-and-traversal ()
  (let* ((parent (make-temp-file "nl-llm-static-test-" t))
         (directory (expand-file-name "static" parent))
         (index (expand-file-name "index.html" directory))
         (outside (expand-file-name "outside.txt" parent))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key nil)
         (nl-llm-server-static-directory directory))
    (unwind-protect
        (progn
          (make-directory directory)
          (with-temp-file index (insert "static-index"))
          (with-temp-file outside (insert "outside"))
          (let ((served (nl-llm-server--route "GET" "/" nil nil))
                (traversal (nl-llm-server--route "GET" "/../outside.txt" nil nil)))
            (should (= (car served) 200))
            (should (equal (cadr served) "static-index"))
            (should (equal (nth 2 served) "application/octet-stream"))
            (should (= (car traversal) 404))))
      (delete-directory parent t))))

(ert-deftest nl-llm-server-reference-slot-action-disabled-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-slot-action-disabled.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route "POST" "/slots/0" nil
                                      '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-slot-validation-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-slot-validation.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (nl-llm-server-slot-save-directory "/tmp/"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-test-slot-empty-cache-actions ()
  (let* ((directory (make-temp-file "nl-llm-slot-test-" t))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-slot-save-directory directory)
         (headers '(("Authorization" . "Bearer fixture-key")))
         (saved nil) (restored nil) (erased nil))
    (unwind-protect
        (progn
          (setq saved (nl-llm-server--route "POST" "/slots/0?action=save"
                                            '(:filename "empty.bin") headers)
                restored (nl-llm-server--route "POST" "/slots/0?action=restore"
                                               '(:filename "empty.bin") headers)
                erased (nl-llm-server--route "POST" "/slots/0?action=erase" nil headers))
          (should (= (car saved) 200))
          (should (= (plist-get (cadr saved) :n_written) 36))
          (should (= (car restored) 200))
          (should (= (plist-get (cadr restored) :n_read) 36))
          (should (= (car erased) 200))
          (should (= (plist-get (cadr erased) :n_erased) 0)))
      (delete-directory directory t))))

(ert-deftest nl-llm-server-reference-idle-slots-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-slots-idle.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :false-object :json-false :null-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route "GET" "/slots" nil
                                      '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (eq (plist-get (aref (cadr route) 0) :is_processing) :json-false))
    (should (eq (plist-get (aref (cadr route) 0) :speculative) :json-false))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-no-idle-slot-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-slots-no-slot.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend
          (plist-put (nl-llm-server-test-backend)
                     :slot-list
                     (lambda ()
                       (vector (list :id 0 :n_ctx 128 :speculative nil
                                     :is_processing t)))))
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route (plist-get fixture :method)
                                      (plist-get fixture :path) nil
                                      '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-router-lifecycle-fixture ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-router-lifecycle.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-router-backend))
         (headers '(("Authorization" . "Bearer fixture-key")))
         (model (plist-get fixture :model))
         (initial (nl-llm-server--route "GET" "/models" nil headers))
         (initial-entry (aref (plist-get (cadr initial) :data) 0))
         (load (nl-llm-server--route "POST" "/models/load"
                                     (list :model model) headers))
         (loaded-route (nl-llm-server--route "GET" "/models" nil headers))
         (loaded-entry (aref (plist-get (cadr loaded-route) :data) 0))
         (already-loaded (nl-llm-server--route "POST" "/models/load"
                                               (list :model model) headers))
         (unload (nl-llm-server--route "POST" "/models/unload?wait=1"
                                       (list :model model) headers))
         (unloaded-route (nl-llm-server--route "GET" "/models" nil headers))
         (unloaded-entry (aref (plist-get (cadr unloaded-route) :data) 0))
         (already-unloaded (nl-llm-server--route "POST" "/models/unload"
                                                 (list :model model) headers))
         (missing-load (nl-llm-server--route "POST" "/models/load"
                                             '(:model "missing") headers))
         (missing-unload (nl-llm-server--route "POST" "/models/unload"
                                               '(:model "missing") headers)))
    (should (equal (plist-get (plist-get initial-entry :status) :value)
                   (plist-get fixture :initial_status)))
    (should (equal (nl-llm-server-test--canonical-json
                    (list :status (car load) :body (cadr load)))
                   (nl-llm-server-test--canonical-json (plist-get fixture :load))))
    (should (equal (plist-get (plist-get loaded-entry :status) :value)
                   (plist-get fixture :loaded_status)))
    (should (equal (nl-llm-server-test--canonical-json
                    (list :status (car already-loaded) :body (cadr already-loaded)))
                   (nl-llm-server-test--canonical-json
                    (plist-get fixture :already_loaded))))
    (should (equal (nl-llm-server-test--canonical-json
                    (list :status (car unload) :body (cadr unload)))
                   (nl-llm-server-test--canonical-json (plist-get fixture :unload))))
    (should (equal (plist-get (plist-get unloaded-entry :status) :value)
                   (plist-get fixture :unloaded_status)))
    (should (equal (nl-llm-server-test--canonical-json
                    (list :status (car already-unloaded) :body (cadr already-unloaded)))
                   (nl-llm-server-test--canonical-json
                    (plist-get fixture :already_unloaded))))
    (should (equal (nl-llm-server-test--canonical-json
                    (list :status (car missing-load) :body (cadr missing-load)))
                   (nl-llm-server-test--canonical-json (plist-get fixture :missing_load))))
    (should (equal (nl-llm-server-test--canonical-json
                    (list :status (car missing-unload) :body (cadr missing-unload)))
                   (nl-llm-server-test--canonical-json
                    (plist-get fixture :missing_unload))))))

(ert-deftest nl-llm-server-router-selects-several-loaded-child-backends ()
  (let* ((children (make-hash-table :test #'equal))
         (loaded (make-hash-table :test #'equal))
         (make-child
          (lambda (name text)
            (let ((backend (nl-llm-server-test-backend)))
              (setq backend
                    (plist-put backend :model-info
                               (lambda () (list :id name :created 0 :n-slots 1))))
              (setq backend
                    (plist-put backend :generate
                               (lambda (_prompt _params callback)
                                 (funcall callback 1 text nil)
                                 (list :stop-reason "limit" :predicted-n 1
                                       :prompt-ms 0.0 :predicted-ms 0.0))))
              backend)))
         (alpha (funcall make-child "alpha" "from-alpha"))
         (beta (funcall make-child "beta" "from-beta"))
         (router (nl-llm-server-test-backend)))
    (puthash "alpha" alpha children)
    (puthash "beta" beta children)
    (setq router
          (plist-put router :router-model-state
                     (lambda (name)
                       (when (gethash name children)
                         (list :name name :status
                               (if (gethash name loaded) "loaded" "unloaded"))))))
    (setq router
          (plist-put router :router-child-backend
                     (lambda (name)
                       (and (gethash name loaded) (gethash name children)))))
    (setq router
          (plist-put router :router-model-list
                     (lambda (_query)
                       (list :object "list"
                             :data
                             (vector
                              (list :id "alpha" :status
                                    (list :value (if (gethash "alpha" loaded)
                                                     "loaded" "unloaded")))
                              (list :id "beta" :status
                                    (list :value (if (gethash "beta" loaded)
                                                     "loaded" "unloaded"))))))))
    (setq router
          (plist-put router :router-load
                     (lambda (body)
                       (let ((name (plist-get body :model)))
                         (if (gethash name children)
                             (progn (puthash name t loaded)
                                    (list 200 (list :success t) nil))
                           (list 404 (cdr (nl-llm-server--error
                                           404 "File Not Found" 404
                                           "not_found_error")) nil))))))
    (setq router
          (plist-put router :router-unload
                     (lambda (body _query)
                       (let ((name (plist-get body :model)))
                         (if (gethash name loaded)
                             (progn (remhash name loaded)
                                    (list 200 (list :success t) nil))
                           (list 400 (cdr (nl-llm-server--error
                                           400 "model is not running" 400
                                           "invalid_request_error")) nil))))))
    (let* ((nl-llm-server-backend router)
           (headers nil)
           (alpha-before (nl-llm-server--route
                          "POST" "/v1/completions"
                          '(:model "alpha" :prompt "hi") headers))
           (load-alpha (nl-llm-server--route "POST" "/models/load"
                                             '(:model "alpha") headers))
           (load-beta (nl-llm-server--route "POST" "/models/load"
                                            '(:model "beta") headers))
           (listing (nl-llm-server--route "GET" "/models" nil headers))
           (v1-listing (nl-llm-server--route "GET" "/v1/models" nil headers))
           (alpha-response (nl-llm-server--route
                            "POST" "/v1/completions"
                            '(:model "alpha" :prompt "hi") headers))
           (beta-response (nl-llm-server--route
                           "POST" "/v1/completions"
                           '(:model "beta" :prompt "hi") headers))
           (unload-alpha (nl-llm-server--route "POST" "/models/unload"
                                               '(:model "alpha") headers))
           (alpha-after (nl-llm-server--route
                         "POST" "/v1/completions"
                         '(:model "alpha" :prompt "hi") headers))
           (alpha-autoload (nl-llm-server--route
                            "POST" "/v1/completions?autoload=true"
                            '(:model "alpha" :prompt "hi") headers))
           (beta-props (nl-llm-server--route
                        "GET" "/props?model=beta" nil headers))
           (beta-after (nl-llm-server--route
                        "POST" "/v1/completions"
                        '(:model "beta" :prompt "hi") headers))
           (unknown (nl-llm-server--route
                     "POST" "/v1/completions"
                     '(:model "missing" :prompt "hi") headers)))
      (should (= (car alpha-before) 400))
      (should (equal (plist-get (plist-get (cadr alpha-before) :error) :message)
                     "model is not loaded"))
      (should (= (car load-alpha) 200))
      (should (= (car load-beta) 200))
      (should (equal (plist-get (aref (plist-get (cadr listing) :data) 0)
                                :status)
                     '(:value "loaded")))
      (should (equal (plist-get (aref (plist-get (cadr listing) :data) 1)
                                :status)
                     '(:value "loaded")))
      (should (equal (plist-get (aref (plist-get (cadr v1-listing) :data) 0)
                                :id)
                     "alpha"))
      (should (equal (plist-get (cadr beta-props) :id) "beta"))
      (should (equal (plist-get (aref (plist-get (cadr alpha-response) :choices) 0)
                                :text) "from-alpha"))
      (should (equal (plist-get (aref (plist-get (cadr beta-response) :choices) 0)
                                :text) "from-beta"))
      (should (= (car unload-alpha) 200))
      (should (= (car alpha-after) 400))
      (should (= (car alpha-autoload) 200))
      (should (equal (plist-get (aref (plist-get (cadr beta-after) :choices) 0)
                                :text) "from-beta"))
      (should (= (car unknown) 400))
      (should (string-match-p "model 'missing' not found"
                              (plist-get (plist-get (cadr unknown) :error)
                                         :message))))))

(ert-deftest nl-llm-server-reference-props-update-disabled-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-props-update-disabled.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route "POST" "/props" (plist-get fixture :request)
                                      '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-disabled-model-endpoints ()
  (let ((nl-llm-server-backend
         (plist-put (nl-llm-server-test-backend) :rerank nil))
        (nl-llm-server-api-key "fixture-key"))
    (dolist (name '("server-rerank-disabled.json" "server-embeddings-disabled.json"))
      (let* ((fixture-path (expand-file-name (concat "fixtures/" name)
                                             nl-llm-server-test--directory))
             (fixture (json-parse-string (with-temp-buffer
                                           (insert-file-contents fixture-path)
                                           (buffer-string))
                                         :object-type 'plist :array-type 'list))
             (route (nl-llm-server--route (plist-get fixture :method)
                                          (plist-get fixture :path)
                                          (plist-get fixture :request)
                                          '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get fixture :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get fixture :body))))))))

(ert-deftest nl-llm-server-reference-rerank-validation ()
  (let* ((fixture-path (expand-file-name "fixtures/server-rerank-validation.json"
                                         nl-llm-server-test--directory))
         (fixture (nl-llm-server--parse-json
                   (with-temp-buffer
                     (insert-file-contents fixture-path)
                     (buffer-string))))
         (called nil)
         (seen-top-n nil)
         (backend (plist-put (nl-llm-server-test-backend) :rerank
                             (lambda (body)
                               (let* ((documents
                                       (nl-llm-server--rerank-documents body))
                                      (items (if (vectorp documents)
                                                 (append documents nil) documents)))
                                 (setq called t
                                       seen-top-n (plist-get body :top_n))
                                 (cl-loop for index below (length items)
                                          collect (list :index index
                                                        :score (- 1.0 (* index 0.1))
                                                        :tokens_evaluated 7)))))))
    (let ((nl-llm-server-backend backend))
      (dolist (case (plist-get fixture :cases))
        (setq called nil)
        (let ((route (nl-llm-server--route "POST" "/rerank"
                                           (plist-get case :request) nil)))
          (should (= (car route) (plist-get case :status)))
          (if (= (car route) 400)
              (progn
                (should-not called)
                (should (equal (nl-llm-server-test--reference-json (cadr route))
                               (nl-llm-server-test--reference-json
                                (nth (plist-get case :expected_id)
                                     (plist-get fixture :expected))))))
            (progn
              (unless called
                (error "rerank callback was skipped for %s (status %s)"
                       (plist-get case :name) (car route)))
              (should (= seen-top-n (plist-get case :normalized_top_n)))
              (should (= (if (vectorp (cadr route))
                             (length (cadr route))
                           (length (plist-get (cadr route) :results)))
                         (plist-get case :result_count))))))))))

(ert-deftest nl-llm-server-reference-openai-n-schema-fixture ()
  "Compare OpenAI choice-count conversion with captured b13726 responses."
  (let* ((fixture-path (expand-file-name "fixtures/server-n.json"
                                         nl-llm-server-test--directory))
         (fixture (nl-llm-server--parse-json
                   (with-temp-buffer
                     (insert-file-contents fixture-path)
                     (buffer-string))))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route
                    "POST" "/v1/chat/completions"
                    (plist-get case :request) nil)))
        (should (= (car route) (plist-get case :status)))
        (if (= (car route) 200)
            (should (= (length (plist-get (cadr route) :choices))
                       (plist-get case :choices)))
          (should (equal (nl-llm-server-test--reference-json (cadr route))
                         (nl-llm-server-test--reference-json
                          (nth (plist-get case :expected_id)
                               (plist-get fixture :expected))))))))))

(ert-deftest nl-llm-server-reference-n-predict-alias-schema-fixture ()
  "Compare n_predict aliases and integer conversion with b13726 captures."
  (let* ((fixture-path
          (expand-file-name "fixtures/server-n-predict-schema.json"
                            nl-llm-server-test--directory))
         (fixture (nl-llm-server--parse-json
                   (with-temp-buffer
                     (insert-file-contents fixture-path)
                     (buffer-string))))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route "POST" "/completion"
                                         (plist-get case :request) nil)))
        (should (= (car route) (plist-get case :status)))
        (if (= (car route) 200)
            (should (= (plist-get (plist-get (cadr route) :generation_settings)
                                  :n_predict)
                       (plist-get case :n_predict)))
          (should (equal (nl-llm-server-test--reference-json (cadr route))
                         (nl-llm-server-test--reference-json
                          (nth (plist-get case :expected_id)
                               (plist-get fixture :expected))))))))))

(ert-deftest nl-llm-server-reference-n-probs-alias-schema-fixture ()
  "Compare n_probs alias selection and conversion with b13726 captures."
  (let* ((fixture-path
          (expand-file-name "fixtures/server-n-probs-schema.json"
                            nl-llm-server-test--directory))
         (fixture (nl-llm-server--parse-json
                   (with-temp-buffer
                     (insert-file-contents fixture-path)
                     (buffer-string))))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route "POST" "/completion"
                                         (plist-get case :request) nil)))
        (should (= (car route) (plist-get case :status)))
        (if (= (car route) 200)
            (should (= (plist-get (plist-get (cadr route) :generation_settings)
                                  :n_probs)
                       (plist-get case :n_probs)))
          (should (equal (nl-llm-server-test--reference-json (cadr route))
                         (nl-llm-server-test--reference-json
                          (nth (plist-get case :expected_id)
                               (plist-get fixture :expected))))))))))

(ert-deftest nl-llm-server-reference-chat-logprobs-fixture ()
  "Compare chat logprobs JSON conversion with b13726 captures."
  (let* ((fixture-path (expand-file-name "fixtures/server-chat-logprobs.json"
                                         nl-llm-server-test--directory))
         (fixture (nl-llm-server--parse-json
                   (with-temp-buffer
                     (insert-file-contents fixture-path)
                     (buffer-string))))
         (backend (plist-put (nl-llm-server-test-backend) :generate
                             (lambda (_ids _params callback)
                               (funcall callback
                                        120 "x"
                                        (list :prob 0.5
                                              :top
                                              (vconcat
                                               (cl-loop for id below 8
                                                        collect
                                                        (list :id id
                                                              :piece (number-to-string id)
                                                              :prob 0.1)))))
                               (list :stop-reason "limit" :predicted-ms 0.0))))
         (nl-llm-server-backend backend))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route
                    "POST" "/v1/chat/completions"
                    (plist-get case :request) nil)))
        (should (= (car route) (plist-get case :status)))
        (if (= (car route) 200)
            (let* ((choices (plist-get (cadr route) :choices))
                   (logs (and (> (length choices) 0)
                              (plist-get (aref choices 0) :logprobs)))
                   (content (if logs (plist-get logs :content) []))
                   (counts (cl-loop for item across content
                                    collect (length
                                             (plist-get item :top_logprobs)))))
              (should (equal counts (plist-get case :top_counts))))
          (should (equal (nl-llm-server-test--reference-json (cadr route))
                         (nl-llm-server-test--reference-json
                          (nth (plist-get case :expected_id)
                               (plist-get fixture :expected))))))))))

(ert-deftest nl-llm-server-rerank-formats-and-sorts-reference-ranks ()
  (let* ((backend (plist-put (nl-llm-server-test-backend) :rerank
                             (lambda (_body)
                               (list (list :index 0 :score 0.2
                                           :tokens_evaluated 3)
                                     (list :index 1 :score 0.9
                                           :tokens_evaluated 4)
                                     (list :index 2 :score 0.5
                                           :tokens_evaluated 5)))))
         (body '(:query "q" :texts ["alpha" "beta" "gamma"]
                 :top_n 2 :return_text t))
         (nl-llm-server-backend backend)
         (route (nl-llm-server--route "POST" "/rerank" body nil)))
    (should (= (car route) 200))
    (should (equal (cadr route)
                   [(:index 1 :score 0.9 :text "beta")
                    (:index 2 :score 0.5 :text "gamma")])))
  (let* ((backend (plist-put (nl-llm-server-test-backend) :rerank
                             (lambda (_body)
                               (list (list :index 0 :score 0.2
                                           :tokens_evaluated 3)
                                     (list :index 1 :score 0.9
                                           :tokens_evaluated 4)))))
         (body '(:query "q" :documents ["alpha" "beta"] :top_n 2))
         (nl-llm-server-backend backend)
         (route (nl-llm-server--route "POST" "/rerank" body nil)))
    (should (= (car route) 200))
    (should (equal (cadr route)
                   (list :model "test-model" :object "list"
                         :usage (list :prompt_tokens 7 :total_tokens 7)
                         :results [(:index 1 :relevance_score 0.9)
                                   (:index 0 :relevance_score 0.2)])))))

(ert-deftest nl-llm-server-default-backend-rerank-protocol ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (route (nl-llm-server--route
                 "POST" "/rerank"
                 '(:query "machine learning"
                   :documents ["machine" "machine learning" "other"]
                   :top_n 2)
                 nil)))
    (should (= (car route) 200))
    (should (equal (cadr route)
                   '(:model "test-model" :object "list"
                     :usage (:prompt_tokens 10 :total_tokens 10)
                     :results [(:index 1 :relevance_score 1.0)
                               (:index 0 :relevance_score 0.5)])))))

(ert-deftest nl-llm-server-reference-embeddings-validation ()
  (let* ((fixture-path (expand-file-name "fixtures/server-embeddings-validation.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null))
         (backend (plist-put (nl-llm-server-test-backend)
                             :embeddings-enabled t))
         (backend (plist-put backend :tokenize (lambda (_text &optional _special) '(1))))
         (backend (plist-put backend :embed (lambda (_text) (make-vector 16 0.0))))
         (nl-llm-server-backend backend))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request) nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-embeddings-batches-and-token-prompts ()
  (let* ((backend (plist-put (nl-llm-server-test-backend)
                             :embeddings-enabled t))
         (embed (plist-get backend :embed))
         seen
         (nl-llm-server-backend
          (plist-put backend :embed
                     (lambda (prompt)
                       (push prompt seen)
                       (funcall embed prompt)))))
    (let ((route (nl-llm-server--route "POST" "/v1/embeddings"
                                       '(:input ("alpha" "beta")) nil)))
      (should (= (car route) 200))
      (should (= (length (plist-get (cadr route) :data)) 2))
      (should (equal (nreverse seen) '("alpha" "beta"))))
    (setq seen nil)
    (let ((route (nl-llm-server--route "POST" "/embeddings"
                                       '(:input (1 2)) nil)))
      (should (= (car route) 200))
      (should (= (length seen) 1))
      (should (equal (car seen) "12")))))

(ert-deftest nl-llm-server-reference-completion-options-zero-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-completion-options-zero.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route "POST" "/completion"
                                      (plist-get fixture :request)
                                      '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-completion-option-cases ()
  (let* ((fixture-path (expand-file-name "fixtures/server-completion-option-cases.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (should (= (length (plist-get fixture :cases)) 63))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route
                    "POST" "/completion" (plist-get case :request)
                    '(("Authorization" . "Bearer fixture-key")))))
        (unless (= (car route) (plist-get case :status))
          (ert-fail (format "case %s option %s=%S status %s, expected %s"
                            (plist-get case :case) (plist-get case :option)
                            (plist-get case :value) (car route)
                            (plist-get case :status))))
        (unless
            (if (= (car route) 200)
                (equal (nl-llm-server-test--canonical-json
                        (plist-get (cadr route) :generation_settings))
                       (nl-llm-server-test--canonical-json
                        (plist-get (plist-get case :body) :generation_settings)))
              (equal (nl-llm-server-test--canonical-json (cadr route))
                     (nl-llm-server-test--canonical-json (plist-get case :body))))
          (ert-fail (format "case %s option %s=%S differs from b13726"
                            (plist-get case :case) (plist-get case :option)
                            (plist-get case :value))))))))

(ert-deftest nl-llm-server-reference-completion-random-options ()
  (let ((nl-llm-server-backend (nl-llm-server-test-backend))
        (nl-llm-server-api-key "fixture-key"))
    (dolist (seed '(13726 2026 17 91 65537 424242 9001))
      (let* ((fixture-path
              (expand-file-name (format "fixtures/server-completion-options-random-%d.json"
                                         seed)
                                nl-llm-server-test--directory))
             (fixture (json-parse-string (with-temp-buffer
                                           (insert-file-contents fixture-path)
                                           (buffer-string))
                                         :object-type 'plist :array-type 'list
                                         :null-object nil :false-object nil)))
        (should (= (plist-get fixture :seed) seed))
        (should (= (length (plist-get fixture :cases)) 80))
        (dolist (case (plist-get fixture :cases))
          (let ((route (nl-llm-server--route
                        "POST" "/completion" (plist-get case :request)
                        '(("Authorization" . "Bearer fixture-key")))))
            (unless (= (car route) (plist-get case :status))
              (ert-fail (format "seed %d case %d status %s, expected %s"
                                seed (plist-get case :case) (car route)
                                (plist-get case :status))))
            (unless
                (if (= (car route) 200)
                    (equal (nl-llm-server-test--canonical-json
                            (plist-get (cadr route) :generation_settings))
                           (nl-llm-server-test--canonical-json
                            (plist-get (plist-get case :body) :generation_settings)))
                  (equal (nl-llm-server-test--canonical-json (cadr route))
                         (nl-llm-server-test--canonical-json (plist-get case :body))))
              (ert-fail (format "seed %d case %d option projection differs from b13726"
                                seed (plist-get case :case))))))))))

(ert-deftest nl-llm-server-reference-lora-adapter-protocol ()
  (let* ((fixture-path (expand-file-name "fixtures/server-lora-adapters.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route
                    (plist-get case :method) "/lora-adapters"
                    (plist-get case :request)
                    '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-responses-completion-envelope ()
  (let* ((fixture-path (expand-file-name "fixtures/server-responses-completion.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (reference (plist-get fixture :body))
         (route (nl-llm-server--route
                 "POST" "/v1/responses" (plist-get fixture :request)
                 '(("Authorization" . "Bearer fixture-key"))))
         (actual (cadr route))
         (reference-item (elt (plist-get reference :output) 0))
         (actual-item (elt (plist-get actual :output) 0))
         (reference-part (elt (plist-get reference-item :content) 0))
         (actual-part (elt (plist-get actual-item :content) 0)))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (plist-get actual :object) (plist-get reference :object)))
    (should (equal (plist-get actual :status) (plist-get reference :status)))
    (should (equal (plist-get actual :model) (plist-get reference :model)))
    (should (> (plist-get actual :created_at) 0))
    (should (null (plist-get actual :completed_at)))
    (should (equal (plist-get actual-item :type) (plist-get reference-item :type)))
    (should (equal (plist-get actual-item :role) (plist-get reference-item :role)))
    (should (equal (plist-get actual-item :status) (plist-get reference-item :status)))
    (should (equal (plist-get actual-part :type) (plist-get reference-part :type)))
    (should (equal (nl-llm-server-test--canonical-json
                    (plist-get actual-part :annotations))
                   (nl-llm-server-test--canonical-json
                    (plist-get reference-part :annotations))))
    (should (equal (nl-llm-server-test--canonical-json
                    (plist-get actual-part :logprobs))
                   (nl-llm-server-test--canonical-json
                    (plist-get reference-part :logprobs))))
    (should (equal (plist-get (plist-get actual :incomplete_details) :reason)
                   (plist-get (plist-get reference :incomplete_details) :reason)))
    (should (= (plist-get (plist-get actual :usage) :output_tokens)
               (plist-get (plist-get reference :usage) :output_tokens)))))

(ert-deftest nl-llm-server-reference-post-only-methods ()
  (let* ((fixture-path (expand-file-name "fixtures/server-post-only-methods.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path) nil
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-post-only-endpoints ()
  (let* ((fixture-path (expand-file-name "fixtures/server-post-only.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-required-completion-fields ()
  (let* ((fixture-path (expand-file-name "fixtures/server-required-fields.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-chat-logprobs-validation ()
  (let* ((fixture-path (expand-file-name "fixtures/server-chat-logprobs-validation.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null :false-object :json-false))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request) nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-responses-validation-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-responses-validation.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object :json-null))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-responses-passes-rendered-input-and-options ()
  (let* ((backend (nl-llm-server-test-backend 1))
         (generate (plist-get backend :generate))
         (tokenize (plist-get backend :tokenize))
         seen-prompt seen-tools seen-limit
         (nl-llm-server-backend
          (plist-put
           (plist-put backend :tokenize
                      (lambda (prompt &optional special)
                        (setq seen-prompt prompt)
                        (funcall tokenize prompt special)))
           :generate
           (lambda (prompt parameters callback)
             (setq seen-tools (plist-get parameters :tools)
                   seen-limit (plist-get parameters :n_predict))
             (funcall generate prompt parameters callback))))
         (route (nl-llm-server--route
                 "POST" "/v1/responses"
                 '(:input ((:role "user" :content "hello")
                           (:type "function_call_output" :call_id "call_1"
                            :output "tool-result"))
                   :max_output_tokens 1 :tools ((:type "function" :name "lookup"))) nil)))
    (should (= (car route) 200))
    (should (string-match-p "hello" seen-prompt))
    (should (string-match-p "tool-result" seen-prompt))
    (should (equal seen-tools '((:type "function" :name "lookup"))))
    (should (= seen-limit 1))))

(ert-deftest nl-llm-server-reference-token-type-errors ()
  (let* ((fixture-path (expand-file-name "fixtures/server-token-type-errors.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list :null-object :json-null))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-message-required-fields ()
  (let* ((fixture-path (expand-file-name "fixtures/server-message-missing-fields.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-message-shape-cases ()
  (let* ((fixture-path (expand-file-name "fixtures/server-chat-validation.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case fixture)
      (let* ((body (nl-llm-server--parse-json (plist-get case :body_wire)))
             (route (nl-llm-server--route "POST" "/apply-template" body nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-message-random-shapes ()
  (let* ((fixture-path (expand-file-name "fixtures/server-message-random.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case fixture)
      (let* ((body (nl-llm-server--parse-json (plist-get case :body_wire)))
             (route (nl-llm-server--route "POST" "/apply-template" body nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-message-render-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-message-render.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-anthropic-count-tokens-system-fixtures ()
  (let* ((fixture-path (expand-file-name "fixtures/server-anthropic-count-tokens.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "system-fixture"))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route "POST" "/v1/messages/count_tokens"
                                         (plist-get case :request)
                                         '(("x-api-key" . "system-fixture")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-infill-unsupported-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-infill-unsupported.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (route (nl-llm-server--route "POST" "/infill"
                                      (plist-get fixture :request)
                                      '(("Authorization" . "Bearer fixture-key")))))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-completion-zero-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-completion-zero.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (headers '(("Authorization" . "Bearer fixture-key")))
         (route (nl-llm-server--route "POST" "/completion"
                                      (plist-get fixture :request) headers)))
    (should (= (car route) (plist-get fixture :status)))
    (should (equal (nl-llm-server-test--canonical-json (cadr route))
                   (nl-llm-server-test--canonical-json (plist-get fixture :body))))))

(ert-deftest nl-llm-server-reference-stop-string-fixture ()
  (let* ((fixture (json-parse-string
                   (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "fixtures/server-stop.json"
                                        nl-llm-server-test--directory))
                     (buffer-string))
                   :object-type 'plist :array-type 'list
                   :false-object :json-false :null-object nil))
         (backend (nl-llm-server-test-backend)))
    (setq backend
          (plist-put backend :generate
                     (lambda (_ids params callback)
                       (let ((count (or (plist-get params :n_predict) 5)))
                         (dotimes (index count)
                           (funcall callback (+ 100 index) "7" nil))
                         (list :stop-reason "limit" :prompt-ms 0.0
                               :predicted-ms 0.0)))))
    (let ((nl-llm-server-backend backend))
      (dolist (case (plist-get fixture :cases))
        (let* ((request (list :prompt "hi" :n_predict 5 :temperature 0 :seed 42))
               (expected (plist-get case :expected))
               route body)
          (when (eq (plist-get case :has_stop) t)
            (setq request (plist-put request :stop (plist-get case :stop))))
          (setq route (nl-llm-server--route "POST" "/completion" request nil)
                body (cadr route))
          (should (= (car route) 200))
          (should (equal (plist-get body :content)
                         (plist-get expected :content)))
          (should (= (plist-get body :tokens_predicted)
                     (plist-get expected :tokens_predicted)))
          (should (equal (plist-get body :stop_type)
                         (plist-get expected :stop_type)))
          (should (equal (plist-get body :stopping_word)
                         (plist-get expected :stopping_word)))
          (should (= (plist-get (plist-get body :timings) :predicted_n)
                     (plist-get expected :predicted_n)))))
      (dolist (case (plist-get fixture :errors))
        (let* ((request (list :prompt "hi" :n_predict 2
                              :stop (plist-get case :stop)))
               (route (nl-llm-server--route "POST" "/completion" request nil)))
          (should (= (car route) (plist-get case :status)))
          (should (equal (nl-llm-server-test--canonical-json (cadr route))
                         (nl-llm-server-test--canonical-json
                          (plist-get case :expected)))))
      (dolist (case (plist-get fixture :messages))
        (let* ((request (list :model "test" :max_tokens 5 :temperature 0
                              :messages (list (list :role "user" :content "hi"))))
               (expected (plist-get case :expected))
               route body)
          (when (plist-member case :stop_sequences)
            (setq request (plist-put request :stop_sequences
                                     (plist-get case :stop_sequences))))
          (setq route (nl-llm-server--route "POST" "/v1/messages" request nil)
                body (cadr route))
          (should (= (car route) 200))
          (should (equal (plist-get body :stop_reason)
                         (plist-get expected :stop_reason)))
          (should (equal (plist-get body :stop_sequence)
                         (plist-get expected :stop_sequence)))
          (should (= (plist-get (plist-get body :usage) :output_tokens)
                     (plist-get expected :output_tokens)))
          (should (equal (mapconcat (lambda (block) (plist-get block :text))
                                    (append (plist-get body :content) nil) "")
                         (plist-get expected :text))))
      (dolist (case (plist-get fixture :message_errors))
        (let* ((request (list :model "test" :max_tokens 2
                              :messages (list (list :role "user" :content "hi"))
                              :stop_sequences (plist-get case :stop_sequences)))
               (route (nl-llm-server--route "POST" "/v1/messages" request nil)))
          (should (= (car route) (plist-get case :status)))
          (should (equal (nl-llm-server-test--canonical-json (cadr route))
                         (nl-llm-server-test--canonical-json
                          (plist-get case :expected)))))))))))

(ert-deftest nl-llm-server-reference-token-shapes ()
  (let* ((fixture-path (expand-file-name "fixtures/server-token-shapes.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case fixture)
      (let* ((body (nl-llm-server--parse-json (plist-get case :body_wire)))
             (route (nl-llm-server--route "POST" "/tokenize" body nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-detokenize-shapes ()
  (let* ((fixture-path (expand-file-name "fixtures/server-detokenize-shapes.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend)))
    (dolist (case fixture)
      (let* ((body (nl-llm-server--parse-json (plist-get case :body_wire)))
             (route (nl-llm-server--route "POST" "/detokenize" body nil)))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-tokenizer-hand-cases ()
  (let* ((fixture-path (expand-file-name "fixtures/server-token-edge.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (should (= (length (plist-get fixture :cases)) 60))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route
                    "POST" "/tokenize" (plist-get case :request)
                    '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-reference-cors-preflight-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-cors-preflight.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (server (nl-llm-server-start 0)))
    (unwind-protect
        (let* ((port (process-contact server :service))
               (actual (nl-llm-server-test--http-request port fixture))
               (headers (nth 2 actual)))
          (should (= (car actual) (plist-get fixture :status)))
          (should (equal (cadr actual) ""))
          (let ((case-fold-search t)
                (expected-headers (plist-get fixture :response_headers)))
            (while expected-headers
              (should (string-match-p
                       (regexp-quote
                        (format "%s: %s"
                                (substring (symbol-name (car expected-headers)) 1)
                                (cadr expected-headers))) headers))
              (setq expected-headers (cddr expected-headers)))))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-reference-cors-configured-preflight-fixture ()
  (let* ((fixture-path (expand-file-name "fixtures/server-cors-custom.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (options (plist-get fixture :server_options))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-cors-origins (plist-get options :origins))
         (nl-llm-server-cors-credentials (plist-get options :credentials))
         (nl-llm-server-cors-methods (plist-get options :methods))
         (nl-llm-server-cors-headers (plist-get options :allow_headers))
         (server (nl-llm-server-start 0)))
    (unwind-protect
        (let* ((port (process-contact server :service))
               (actual (nl-llm-server-test--http-request port fixture))
               (headers (nth 2 actual))
               (expected (plist-get fixture :response_headers)))
          (should (= (car actual) (plist-get fixture :status)))
          (should (equal (cadr actual) (plist-get fixture :body)))
          (let ((case-fold-search t))
            (while expected
              (should (string-match-p
                       (regexp-quote
                        (format "%s: %s"
                                (substring (symbol-name (car expected)) 1)
                                (cadr expected))) headers))
              (setq expected (cddr expected)))))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-completed-stream-replay-and-delete ()
  (should (equal (nl-llm-server--url-decode "m%C3%B6del%2Fcopy")
                 (decode-coding-string
                  (unibyte-string #x6d #xc3 #xb6 #x64 #x65 #x6c #x2f #x63 #x6f #x70 #x79)
                  'utf-8)))
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-stream-sessions (make-hash-table :test #'equal))
         (conversation-id "conv::model/with/slash")
         (body (list :stream t :messages
                     (vector (list :role "user" :content "hello"))))
         (headers (list (cons "X-Conversation-Id" conversation-id)))
         (created (nl-llm-server--route "POST" "/v1/chat/completions"
                                         body headers))
         (query "conv_id=conv%3A%3Amodel%2Fwith%2Fslash")
         (replay (nl-llm-server--route "GET" (concat "/v1/stream?" query)
                                       nil nil))
         (metadata (nl-llm-server--route
                    "POST" "/v1/streams/lookup"
                    (list :conversation_ids (vector conversation-id)) nil)))
    (should (= (car created) 200))
    (should (= (car replay) 200))
    (should (equal (cadr replay) (cadr created)))
    (should (equal (nth 2 replay) "text/event-stream"))
    (should (= (length (cadr metadata)) 1))
    (should (= (plist-get (aref (cadr metadata) 0) :total_bytes)
               (string-bytes (cadr created))))
    (should (= (car (nl-llm-server--route "DELETE"
                                          (concat "/v1/stream?" query)
                                          nil nil)) 204))
    (should (= (car (nl-llm-server--route "GET" (concat "/v1/stream?" query)
                                          nil nil)) 404))))

(ert-deftest nl-llm-server-stream-gc-uses-reference-ttl-without-session-count-cap ()
  (let* ((now (floor (float-time)))
         (nl-llm-server-stream-sessions (make-hash-table :test #'equal)))
    (dotimes (index 70)
      (puthash (format "recent-%d" index)
               (list :data "" :started-at now :completed-at now)
               nl-llm-server-stream-sessions))
    (puthash "expired" (list :data "" :started-at (- now 400)
                              :completed-at (- now 300))
             nl-llm-server-stream-sessions)
    (puthash "active" (list :data "" :started-at (- now 400)
                             :completed-at nil)
             nl-llm-server-stream-sessions)
    (nl-llm-server--stream-gc)
    (should (= (hash-table-count nl-llm-server-stream-sessions) 71))
    (should (null (gethash "expired" nl-llm-server-stream-sessions)))
    (should (gethash "recent-69" nl-llm-server-stream-sessions))
    (should (gethash "active" nl-llm-server-stream-sessions))))

(ert-deftest nl-llm-server-reference-http-header-cases ()
  (let* ((fixture-path (expand-file-name "fixtures/server-http-cases.json"
                                         nl-llm-server-test--directory))
         (fixtures (json-parse-string (with-temp-buffer
                                        (insert-file-contents fixture-path)
                                        (buffer-string))
                                      :object-type 'plist :array-type 'list))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key")
         (server (nl-llm-server-start 0)))
    (unwind-protect
        (let ((port (process-contact server :service)))
          (should (= (length fixtures) 80))
          (dolist (fixture fixtures)
            (let ((actual (nl-llm-server-test--http-request port fixture)))
              (should (= (car actual) (plist-get fixture :status)))
              (should (equal (nl-llm-server-test--canonical-json (cadr actual))
                             (nl-llm-server-test--canonical-json (plist-get fixture :body)))))))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-reference-tokenizer-random-cases ()
  (let* ((fixture-path (expand-file-name "fixtures/server-token-random.json"
                                         nl-llm-server-test--directory))
         (fixture (json-parse-string (with-temp-buffer
                                       (insert-file-contents fixture-path)
                                       (buffer-string))
                                     :object-type 'plist :array-type 'list
                                     :null-object nil :false-object nil))
         (nl-llm-server-backend (nl-llm-server-test-backend))
         (nl-llm-server-api-key "fixture-key"))
    (should (= (plist-get fixture :seed) 13726))
    (should (= (length (plist-get fixture :cases)) 1000))
    (dolist (case (plist-get fixture :cases))
      (let ((route (nl-llm-server--route (plist-get case :method)
                                         (plist-get case :path)
                                         (plist-get case :request)
                                         '(("Authorization" . "Bearer fixture-key")))))
        (should (= (car route) (plist-get case :status)))
        (should (equal (nl-llm-server-test--canonical-json (cadr route))
                       (nl-llm-server-test--canonical-json (plist-get case :body))))))))

(ert-deftest nl-llm-server-async-backend-polls-until-complete ()
  (let* ((started 0)
         (polled 0)
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback)
                               (setq started (1+ started))
                               (vector callback 0))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (setq polled (1+ polled))
                               (if (= (aref job 1) 0)
                                   (progn (aset job 1 1) nil)
                                 (funcall (aref job 0) 120 "x" nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (nl-llm-server-backend backend)
         (route (nl-llm-server--route "POST" "/v1/completions"
                                      '(:prompt "hello" :max_tokens 1) nil)))
    (should (= (car route) 200))
    (should (= started 1))
    (should (= polled 2))
    (should (equal (plist-get (aref (plist-get (cadr route) :choices) 0) :text)
                   "x"))))

(ert-deftest nl-llm-server-async-backend-cancels-on-client-disconnect ()
  (let* ((started 0)
         (cancelled 0)
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params _callback)
                               (setq started (1+ started))
                               'pending-job)))
         (backend (plist-put backend :generate-poll (lambda (_job) nil)))
         (backend (plist-put backend :generate-cancel
                             (lambda (_job) (setq cancelled (1+ cancelled)))))
         (server (nl-llm-server-start 0 backend))
         (client (make-network-process
                  :name "nl-llm-server-disconnect-test" :host "127.0.0.1"
                  :service (process-contact server :service)
                  :coding 'binary :noquery t))
         (close-timer nil))
    (unwind-protect
        (progn
          (setq close-timer (run-at-time 0.05 nil #'delete-process client))
          (process-send-string
           client
           (concat "POST /v1/completions HTTP/1.1\r\n"
                   (format "Host: 127.0.0.1:%s\r\n"
                           (process-contact server :service))
                   "Content-Type: application/json\r\n"
                   "Content-Length: 30\r\n\r\n"
                   "{\"prompt\":\"hi\",\"max_tokens\":1}"))
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline) (= cancelled 0))
              (accept-process-output nil 0.05)))
          (should (= started 1))
          (should (= cancelled 1)))
      (when (timerp close-timer) (cancel-timer close-timer))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-slot-queue-is-fifo-and-fair-after-release ()
  (let* ((backend (nl-llm-server-test-backend))
         (backend (plist-put backend :model-info
                             (lambda () (list :id "queue" :n-slots 2))))
         (nl-llm-server--slot-queues (make-hash-table :test #'eq))
         (first (nl-llm-server--slot-enqueue backend))
         (second (nl-llm-server--slot-enqueue backend))
         (third (nl-llm-server--slot-enqueue backend))
         (fourth (nl-llm-server--slot-enqueue backend))
         (fifth (nl-llm-server--slot-enqueue backend)))
    (should (eq (aref first 0) :active))
    (should (eq (aref second 0) :active))
    (should (equal (mapcar (lambda (ticket) (aref ticket 0))
                           (plist-get (nl-llm-server--slot-state backend) :waiters))
                   '(:queued :queued :queued)))
    (nl-llm-server--slot-release first)
    (should (eq (aref third 0) :active))
    (should (eq (aref fourth 0) :queued))
    (nl-llm-server--slot-release second)
    (should (eq (aref fourth 0) :active))
    (should (eq (aref fifth 0) :queued))
    (nl-llm-server--slot-release third)
    (should (eq (aref fifth 0) :active))
    (nl-llm-server--slot-release fourth)
    (nl-llm-server--slot-release fifth)
    (should (= (plist-get (nl-llm-server--slot-state backend) :active) 0))))

(ert-deftest nl-llm-server-slot-queue-cancels-a-disconnected-waiter ()
  (let* ((backend (nl-llm-server-test-backend))
         (backend (plist-put backend :model-info
                             (lambda () (list :id "queue" :n-slots 1))))
         (nl-llm-server--slot-queues (make-hash-table :test #'eq))
         (blocker (nl-llm-server--slot-enqueue backend))
         (client (make-network-process
                  :name "nl-llm-server-dead-waiter" :server t
                  :host "127.0.0.1" :service 0 :noquery t))
         ticket)
    (set-process-sentinel client #'nl-llm-server--sentinel)
    (let ((nl-llm-server--active-process client))
      (setq ticket (nl-llm-server--slot-enqueue backend)))
    (process-put client 'nl-llm-slot-ticket ticket)
    (delete-process client)
    (should (eq (aref ticket 0) :cancelled))
    (should (null (plist-get (nl-llm-server--slot-state backend) :waiters)))
    (should (= (plist-get (nl-llm-server--slot-state backend) :active) 1))
    (nl-llm-server--slot-release blocker)
    (should (= (plist-get (nl-llm-server--slot-state backend) :active) 0))))

(ert-deftest nl-llm-server-delete-cancels-resumable-generation ()
  (let* ((poll-count 0)
         (cancelled 0)
         (conversation-id "resume::model/with/slash")
         (query "conv_id=resume%3A%3Amodel%2Fwith%2Fslash")
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params _callback) 'resume-job)))
         (backend (plist-put backend :generate-poll
                             (lambda (_job)
                               (setq poll-count (1+ poll-count))
                               (when (= poll-count 1)
                                 (should (= (car (nl-llm-server--route
                                                 "DELETE"
                                                 (concat "/v1/stream?" query)
                                                 nil nil)) 204)))
                               nil)))
         (backend (plist-put backend :generate-cancel
                             (lambda (job)
                               (should (eq job 'resume-job))
                               (setq cancelled (1+ cancelled)))))
         (nl-llm-server-backend backend)
         (nl-llm-server-stream-sessions (make-hash-table :test #'equal))
         (nl-llm-server-stream-jobs (make-hash-table :test #'equal))
         (nl-llm-server-stream-cancelled (make-hash-table :test #'equal))
         (nl-llm-server--active-stream-id conversation-id)
         (created (nl-llm-server--route
                   "POST" "/v1/chat/completions"
                   '(:stream t :messages [(:role "user" :content "hello")])
                   (list (cons "X-Conversation-Id" conversation-id)))))
    (should (= (car created) 200))
    (should (= poll-count 1))
    (should (= cancelled 1))
    (should (null (gethash conversation-id nl-llm-server-stream-jobs)))
    (should (null (gethash conversation-id nl-llm-server-stream-sessions)))
    (should (null (gethash conversation-id nl-llm-server-stream-cancelled)))
    (should (= (car (nl-llm-server--route
                     "GET" (concat "/v1/stream?" query) nil nil)) 404))))

(ert-deftest nl-llm-server-async-completed-stream-remains-resumable ()
  (let* ((poll-count 0)
         (conversation-id "resume::async-model")
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback)
                               (vector callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (setq poll-count (1+ poll-count))
                               (if (= poll-count 1)
                                   nil
                                 (funcall (aref job 0) 120 "resumed" nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (nl-llm-server-backend backend)
         (nl-llm-server-stream-sessions (make-hash-table :test #'equal))
         (nl-llm-server-stream-jobs (make-hash-table :test #'equal))
         (nl-llm-server-stream-cancelled (make-hash-table :test #'equal))
         (nl-llm-server--active-stream-id conversation-id)
         (created (nl-llm-server--route
                   "POST" "/v1/chat/completions"
                   '(:stream t :messages [(:role "user" :content "hello")])
                   (list (cons "X-Conversation-Id" conversation-id))))
         (replay (nl-llm-server--route
                  "GET" "/v1/stream?conv_id=resume%3A%3Aasync-model&from=0"
                  nil nil))
         (lookup (nl-llm-server--route
                  "POST" "/v1/streams/lookup"
                  (list :conversation_ids (vector conversation-id)) nil)))
    (should (= (car created) 200))
    (should (= poll-count 2))
    (should (= (car replay) 200))
    (should (equal (cadr replay) (cadr created)))
    (should (string-match-p "resumed" (cadr replay)))
    (should (eq (plist-get (aref (cadr lookup) 0) :is_done) t))))

(ert-deftest nl-llm-server-active-stream-replay-includes-current-sse-prefix ()
  (let* ((poll-count 0)
         (active-replay nil)
         (conversation-id "resume::active-stream")
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback) (vector callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (setq poll-count (1+ poll-count))
                               (if (= poll-count 1)
                                   (progn
                                     (funcall (aref job 0) 120 "partial" nil)
                                     (setq active-replay
                                           (nl-llm-server--route
                                            "GET"
                                            "/v1/stream?conv_id=resume%3A%3Aactive-stream&from=0"
                                            nil nil))
                                     nil)
                                 (funcall (aref job 0) 121 "finished" nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (nl-llm-server-backend backend)
         (nl-llm-server-stream-sessions (make-hash-table :test #'equal))
         (nl-llm-server-stream-jobs (make-hash-table :test #'equal))
         (nl-llm-server-stream-cancelled (make-hash-table :test #'equal))
         (nl-llm-server--active-stream-id conversation-id)
         (created (nl-llm-server--route
                   "POST" "/v1/chat/completions"
                   '(:stream t :messages [(:role "user" :content "hello")])
                   (list (cons "X-Conversation-Id" conversation-id))))
         (replay (nl-llm-server--route
                  "GET" "/v1/stream?conv_id=resume%3A%3Aactive-stream&from=0"
                  nil nil)))
    (should (= (car active-replay) 200))
    (should (string-match-p "partial" (cadr active-replay)))
    (should-not (string-match-p (regexp-quote "[DONE]") (cadr active-replay)))
    (should (= (car created) 200))
    (should (= (car replay) 200))
    (should (equal (cadr replay) (cadr created)))
    (should (string-match-p "finished" (cadr replay)))
    (should (string-match-p (regexp-quote "[DONE]") (cadr replay)))))

(ert-deftest nl-llm-server-http-attached-stream-reader-follows-generation ()
  (let* ((get-client nil)
         (get-reply "")
         (post-reply "")
         (poll-count 0)
         (conversation-id "http-follow::model/with/slash")
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback) (vector callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (setq poll-count (1+ poll-count))
                               (if (= poll-count 1)
                                   (progn
                                     (funcall (aref job 0) 120 "partial" nil)
                                     (setq get-client
                                           (make-network-process
                                            :name "nl-llm-server-stream-reader"
                                            :host "127.0.0.1"
                                            :service (process-contact
                                                      nl-llm-server-process :service)
                                            :coding 'binary :noquery t))
                                     (set-process-filter
                                      get-client
                                      (lambda (_process data)
                                        (setq get-reply (concat get-reply data))))
                                     (process-send-string
                                      get-client
                                      (format (concat "GET /v1/stream?conv_id=%s&from=0 HTTP/1.1\r\n"
                                                      "Host: 127.0.0.1:%s\r\n\r\n")
                                              "http-follow%3A%3Amodel%2Fwith%2Fslash"
                                              (process-contact
                                               nl-llm-server-process :service)))
                                     (let ((deadline (+ (float-time) 1)))
                                       (while (and (< (float-time) deadline)
                                                   (not (string-match-p "partial" get-reply)))
                                         (accept-process-output nil 0.02)))
                                     nil)
                                 (funcall (aref job 0) 121 "finished" nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (server (nl-llm-server-start 0 backend))
         (post-client (make-network-process :name "nl-llm-server-stream-poster"
                                            :host "127.0.0.1"
                                            :service (process-contact server :service)
                                            :coding 'binary :noquery t))
         (body "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}") )
    (unwind-protect
        (progn
          (set-process-filter post-client
                              (lambda (_process data)
                                (setq post-reply (concat post-reply data))))
          (process-send-string
           post-client
           (format (concat "POST /v1/chat/completions HTTP/1.1\r\n"
                           "Host: 127.0.0.1:%s\r\n"
                           "X-Conversation-Id: %s\r\n"
                           "Content-Type: application/json\r\n"
                           "Content-Length: %d\r\n\r\n%s")
                   (process-contact server :service) conversation-id
                   (string-bytes body) body))
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (not (string-match-p (regexp-quote "[DONE]") post-reply)))
              (accept-process-output nil 0.02)))
          (should (string-match-p "transfer-encoding: chunked" (downcase get-reply)))
          (should (string-match-p "partial" get-reply))
          (unless (string-match-p "finished" get-reply)
            (error "Attached reader missed later frames: %S" get-reply))
          (should (string-match-p "finished" get-reply))
          (should (string-match-p (regexp-quote "[DONE]") get-reply))
          (should (string-match-p "0\r\n\r\n" get-reply))
          (should (string-match-p (regexp-quote "[DONE]") post-reply))
          (let* ((header-end (string-match "\r\n\r\n" get-reply))
                 (chunked (substring get-reply (+ header-end 4)))
                 (offset 0) chunks finished)
            (while (not finished)
              (let* ((line-end (string-match "\r\n" chunked offset))
                     (size (string-to-number
                            (substring chunked offset line-end) 16)))
                (setq offset (+ line-end 2))
                (if (= size 0)
                    (setq finished t)
                  (push (substring chunked offset (+ offset size)) chunks)
                  (setq offset (+ offset size 2)))))
            (let* ((post-header-end (string-match "\r\n\r\n" post-reply))
                   (post-body (substring post-reply (+ post-header-end 4))))
              (should (equal (apply #'concat (nreverse chunks)) post-body)))))
      (when (process-live-p get-client) (delete-process get-client))
      (when (process-live-p post-client) (delete-process post-client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-http-stream-id-is-bound-to-async-job ()
  (let* ((poll-count 0)
         (conversation-id "http::model/with/slash")
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback) (vector callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (setq poll-count (1+ poll-count))
                               (if (= poll-count 1)
                                   nil
                                 (funcall (aref job 0) 120 "from-http" nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (server (nl-llm-server-start 0 backend))
         (port (process-contact server :service))
         (created (nl-llm-server-test--http-request
                   port
                   (list :method "POST" :path "/v1/chat/completions"
                         :headers (list :X-Conversation-Id conversation-id)
                         :raw-body
                         "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}] }")))
         (replay (nl-llm-server-test--http-request
                  port (list :method "GET"
                             :path "/v1/stream?conv_id=http%3A%3Amodel%2Fwith%2Fslash&from=0"))))
    (unwind-protect
        (progn
          (should (= (car created) 200))
          (should (= poll-count 2))
          (should (= (car replay) 200))
          (should (equal (cadr created) (cadr replay)))
          (should (string-match-p "from-http" (cadr replay))))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-client-disconnect-keeps-conversation-job-resumable ()
  (let* ((client nil)
         (poll-count 0)
         (conversation-id "disconnect::model/with/slash")
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback) (vector callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (setq poll-count (1+ poll-count))
                               (if (process-live-p client)
                                   nil
                                 (funcall (aref job 0) 120 "after-disconnect" nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (server (nl-llm-server-start 0 backend))
         (port (process-contact server :service))
         (body "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")
         (close-timer nil)
         (replay nil))
    (unwind-protect
        (progn
          (setq client (make-network-process
                        :name "nl-llm-server-stream-disconnect"
                        :host "127.0.0.1" :service port :coding 'binary :noquery t))
          (setq close-timer (run-at-time 0.03 nil #'delete-process client))
          (process-send-string
           client (format (concat "POST /v1/chat/completions HTTP/1.1\r\n"
                                  "Host: 127.0.0.1:%d\r\n"
                                  "X-Conversation-Id: %s\r\n"
                                  "Content-Type: application/json\r\n"
                                  "Content-Length: %d\r\n\r\n%s")
                          port conversation-id (string-bytes body) body))
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (or (process-live-p client)
                            (null (plist-get
                                   (gethash conversation-id
                                            nl-llm-server-stream-sessions)
                                   :completed-at))))
              (accept-process-output nil 0.02)))
          (should-not (process-live-p client))
          (should (> poll-count 1))
          (setq replay
                (nl-llm-server-test--http-request
                 port (list :method "GET"
                            :path (concat "/v1/stream?conv_id="
                                          "disconnect%3A%3Amodel%2Fwith%2Fslash&from=0"))))
          (should (= (car replay) 200))
          (should (string-match-p "after-disconnect" (cadr replay))))
      (when (timerp close-timer) (cancel-timer close-timer))
      (when (process-live-p client) (delete-process client))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-async-backend-serves-peer-during-generation ()
  (let* ((job-id 0)
         (second-finished nil)
         (backend (plist-put (nl-llm-server-test-backend) :generate-start
                             (lambda (_ids _params callback)
                               (setq job-id (1+ job-id))
                               (vector job-id callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (if (or (= (aref job 0) 2) second-finished)
                                   (progn
                                     (funcall (aref job 1) 120 "x" nil)
                                     (when (= (aref job 0) 2)
                                       (setq second-finished t))
                                     (list :stop-reason "limit" :predicted-ms 0.0))
                                 nil))))
         (server (nl-llm-server-start 0 backend))
         (port (process-contact server :service))
         (client-1 (make-network-process :name "nl-llm-server-peer-one"
                                         :host "127.0.0.1" :service port
                                         :coding 'binary :noquery t))
         (client-2 (make-network-process :name "nl-llm-server-peer-two"
                                         :host "127.0.0.1" :service port
                                         :coding 'binary :noquery t))
         (reply-1 "") (reply-2 ""))
    (unwind-protect
        (progn
          (set-process-filter client-1
                              (lambda (_process data)
                                (setq reply-1 (concat reply-1 data))))
          (set-process-filter client-2
                              (lambda (_process data)
                                (setq reply-2 (concat reply-2 data))))
          (let ((request (concat "POST /v1/completions HTTP/1.1\r\n"
                                 (format "Host: 127.0.0.1:%s\r\n" port)
                                 "Connection: close\r\n"
                                 "Content-Type: application/json\r\n"
                                 "Content-Length: 30\r\n\r\n"
                                 "{\"prompt\":\"hi\",\"max_tokens\":1}")))
            (process-send-string client-1 request)
            (process-send-string client-2 request))
          (let ((deadline (+ (float-time) 2)))
            (while (and (< (float-time) deadline)
                        (or (not (string-match-p "HTTP/1.1 200" reply-1))
                            (not (string-match-p "HTTP/1.1 200" reply-2))))
              (accept-process-output nil 0.05)))
          (should (= job-id 2))
          (should (string-match-p "HTTP/1.1 200" reply-1))
          (should (string-match-p "HTTP/1.1 200" reply-2)))
      (when (process-live-p client-1) (delete-process client-1))
      (when (process-live-p client-2) (delete-process client-2))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-async-slot-queue-serves-waiters-in-arrival-order ()
  (let* ((job-id 0)
         (first-polls 0)
         (starts nil)
         (backend (plist-put (nl-llm-server-test-backend) :model-info
                             (lambda () (list :id "one-slot" :n-slots 1))))
         (backend (plist-put backend :generate-start
                             (lambda (_ids _params callback)
                               (setq job-id (1+ job-id)
                                     starts (append starts (list job-id)))
                               (vector job-id callback))))
         (backend (plist-put backend :generate-poll
                             (lambda (job)
                               (if (and (= (aref job 0) 1)
                                        (< (setq first-polls (1+ first-polls)) 4))
                                   nil
                                 (funcall (aref job 1) 120
                                          (number-to-string (aref job 0)) nil)
                                 (list :stop-reason "limit" :predicted-ms 0.0)))))
         (server (nl-llm-server-start 0 backend))
         (port (process-contact server :service))
         (clients (list (make-network-process :name "nl-llm-server-slot-one"
                                              :host "127.0.0.1" :service port
                                              :coding 'binary :noquery t)
                        (make-network-process :name "nl-llm-server-slot-two"
                                              :host "127.0.0.1" :service port
                                              :coding 'binary :noquery t)
                        (make-network-process :name "nl-llm-server-slot-three"
                                              :host "127.0.0.1" :service port
                                              :coding 'binary :noquery t)))
         (replies (make-vector 3 ""))
         (timers nil))
    (unwind-protect
        (progn
          (cl-loop for client in clients for index from 0 do
                   (let ((slot index))
                     (set-process-filter
                      client (lambda (_process data)
                               (aset replies slot
                                     (concat (aref replies slot) data))))))
          (let ((request (concat "POST /v1/completions HTTP/1.1\r\n"
                                 (format "Host: 127.0.0.1:%s\r\n" port)
                                 "Connection: close\r\n"
                                 "Content-Type: application/json\r\n"
                                 "Content-Length: 30\r\n\r\n"
                                 "{\"prompt\":\"hi\",\"max_tokens\":1}")))
            (process-send-string (nth 0 clients) request)
            (push (run-at-time 0.02 nil #'process-send-string
                               (nth 1 clients) request) timers)
            (push (run-at-time 0.04 nil #'process-send-string
                               (nth 2 clients) request) timers))
          (let ((deadline (+ (float-time) 5)))
            (while (and (< (float-time) deadline)
                        (cl-some (lambda (reply)
                                   (not (string-match-p "HTTP/1.1 200" reply)))
                                 (append replies nil)))
              (accept-process-output nil 0.02)))
          (should (equal starts '(1 2 3)))
          (should (cl-every (lambda (reply)
                              (string-match-p "HTTP/1.1 200" reply))
                            (append replies nil))))
      (dolist (timer timers)
        (when (timerp timer) (cancel-timer timer)))
      (dolist (client clients)
        (when (process-live-p client) (delete-process client)))
      (nl-llm-server-stop))))

(ert-deftest nl-llm-server-reference-route-aliases-and-input-token-counts ()
  (let* ((backend (plist-put (nl-llm-server-test-backend) :embeddings-enabled t))
         (backend (plist-put backend :rerank
                             (lambda (_request)
                               (list (list :index 0 :score 0.75)))))
         (nl-llm-server-backend backend)
         (messages '((:role "user" :content "hi")))
         (chat-count (nl-llm-server--route
                      "POST" "/chat/completions/input_tokens"
                      (list :messages messages) nil))
         (responses-count (nl-llm-server--route
                           "POST" "/responses/input_tokens"
                           '(:input "hi") nil))
         (response (nl-llm-server--route "POST" "/responses"
                                         '(:input "hi" :max_output_tokens 0) nil))
         (legacy-embedding (nl-llm-server--route "POST" "/embedding"
                                                 '(:input "hi") nil))
         (reranking (nl-llm-server--route "POST" "/v1/reranking"
                                          '(:query "q" :documents ["d"]) nil)))
    (should (= (car chat-count) 200))
    (should (equal (plist-get (cadr chat-count) :object) "response.input_tokens"))
    (should (> (plist-get (cadr chat-count) :input_tokens) 0))
    (should (= (car responses-count) 200))
    (should (> (plist-get (cadr responses-count) :input_tokens) 0))
    (should (= (car response) 200))
    (should (equal (plist-get (cadr response) :object) "response"))
    (should (= (car legacy-embedding) 200))
    (should (plist-member (cadr legacy-embedding) :embedding))
    (should (= (car reranking) 200))
    (should (= (plist-get (aref (plist-get (cadr reranking) :results) 0)
                          :relevance_score)
               0.75))))

(ert-deftest nl-llm-server-infill-hook-receives-request-plist ()
  (let* ((seen nil)
         (backend (plist-put (nl-llm-server-test-backend) :infill
                             (lambda (body)
                               (setq seen body)
                               (list :content "filled"))))
         (nl-llm-server-backend backend)
         (request '(:input "middle" :prefix "before" :suffix "after"))
         (route (nl-llm-server--route "POST" "/infill" request nil)))
    (should (= (car route) 200))
    (should (eq seen request))
    (should (equal (plist-get (cadr route) :content) "filled"))))

(ert-deftest nl-llm-server-control-validates-without-a-live-model-job ()
  (let* ((seen nil)
         (backend (plist-put (nl-llm-server-test-backend) :control
                             (lambda (id action)
                               (setq seen (list id action))
                               (list :success t))))
         (nl-llm-server-backend backend)
         (missing (nl-llm-server--route "POST" "/v1/chat/completions/control"
                                        nil nil))
         (unknown (nl-llm-server--route "POST" "/v1/chat/completions/control"
                                        '(:id "cmpl-1" :action "stop") nil))
         (valid (nl-llm-server--route "POST" "/v1/chat/completions/control"
                                      '(:id "cmpl-1" :action "reasoning_end") nil)))
    (should (= (car missing) 400))
    (should (equal (plist-get (plist-get (cadr missing) :error) :message)
                   "missing completion id"))
    (should (= (car unknown) 400))
    (should (equal (plist-get (plist-get (cadr unknown) :error) :message)
                   "unknown control action"))
    (should (= (car valid) 200))
    (should (equal seen '("cmpl-1" "reasoning_end")))
    (should (equal (plist-get (cadr valid) :success) t))))

(ert-deftest nl-llm-server-optional-feature-routes-use-explicit-hooks ()
  (let* ((calls nil)
         (backend (plist-put (nl-llm-server-test-backend) :tools
                             (lambda (method path query body headers)
                               (setq calls (list method path query body headers))
                               (list 200 (list :accepted t) nil))))
         (nl-llm-server-backend backend)
         (request '(:task "run"))
         (route (nl-llm-server--route "POST" "/tools/tasks?mode=fast"
                                      request '(("X-Test" . "yes")))))
    (should (= (car route) 200))
    (should (equal (cadr route) '(:accepted t)))
    (should (equal calls '("POST" "/tools/tasks" "mode=fast"
                           (:task "run") (("X-Test" . "yes")))))))

(ert-deftest nl-llm-server-json-encoder-preserves-nested-arrays ()
  (should (equal (nl-llm-server--json '((1))) "[[1]]")))

(ert-deftest nl-llm-server-legacy-completion-accepts-token-array-prompt ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion" '(:prompt (1) :n_predict 1) nil)))
    (should (= (car route) 200))
    (should (stringp (nl-llm-server--json (cadr route))))))

(ert-deftest nl-llm-server-anthropic-messages-ignore-null-tool-item ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:json-object t :model "x"
                   :messages ((:json-object t :role "user" :content "hi"))
                   :max_tokens 1 :tools (:json-null)) nil)))
    (should (= (car route) 200))
    (should (stringp (nl-llm-server--json (cadr route))))))

(ert-deftest nl-llm-server-anthropic-messages-ignore-generation-option-types ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:model "x" :messages ((:role "user" :content "hi"))
                   :max_tokens 1 :ignore_eos [nil]) nil)))
    (should (= (car route) 200))))

(ert-deftest nl-llm-server-completion-required-prompt-precedes-option-errors ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/completions" '(:max_tokens 1 :stop [1]) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "[json.exception.out_of_range.403] key 'prompt' not found"))))

(ert-deftest nl-llm-server-completion-accepts-null-lora ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion"
                 '(:prompt "hello" :n_predict 1 :lora :json-null) nil)))
    (should (= (car route) 200))))

(ert-deftest nl-llm-server-sampler-array-validates-element-type ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages ((:role "user" :content "hi"))
                   :max_tokens 1 :samplers (:json-null)) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'samplers': [json.exception.type_error.302] "
                           "type must be string, but is null")))))

(ert-deftest nl-llm-server-invalid-grammar-is-a-request-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion"
                 '(:prompt "hello" :n_predict 1 :grammar "あ") nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Failed to initialize samplers: failed to parse grammar"))))

(ert-deftest nl-llm-server-tool-choice-array-dumps-json-null-correctly ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/apply-template"
                 '(:messages ((:role "user" :content "hi"))
                   :tool_choice (:json-null)) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Invalid tool_choice: [null]"))))

(ert-deftest nl-llm-server-media-error-precedes-tool-call-parser-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages ((:role "user"
                               :content ((:type "image_url"
                                          :image_url (:url "x")))
                               :tool_calls "system"))
                   :max_tokens 1) nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "image input is not supported - hint: if this is "
                           "unexpected, you may need to provide the mmproj")))))

(ert-deftest nl-llm-server-anthropic-boolean-max-tokens-is-numeric ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:model "x" :messages ((:role "user" :content "hi"))
                   :max_tokens t) nil)))
    (should (= (car route) 200))))

(ert-deftest nl-llm-server-tokenize-accepts-top-level-empty-array ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route "POST" "/tokenize" [] nil)))
    (should (= (car route) 200))
    (should (equal (plist-get (cadr route) :tokens) []))))

(ert-deftest nl-llm-server-unknown-reasoning-format-is-a-server-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages ((:role "user" :content "hi"))
                   :max_tokens 1 :reasoning_format "" :seed []) nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Unknown reasoning format: "))))

(ert-deftest nl-llm-server-apply-template-rejects-unsupported-media ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/apply-template"
                 '(:messages ((:role "user"
                               :content ((:type "image_url"
                                          :image_url (:url "x")))))) nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "image input is not supported - hint: if this is "
                           "unexpected, you may need to provide the mmproj")))))

(ert-deftest nl-llm-server-apply-template-unknown-reasoning-format-is-server-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/apply-template"
                 '(:messages ((:role "user" :content "hi"))
                   :reasoning_format "") nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Unknown reasoning format: "))))

(ert-deftest nl-llm-server-anthropic-schema-errors-follow-reference-order ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:model "x" :messages ((:role "user" :content "hi"))
                   :max_tokens 1 :temperature "1" :top_k [] ) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'top_k': "
                           "[json.exception.type_error.302] "
                           "type must be number, but is array")))))

(ert-deftest nl-llm-server-anthropic-max-tokens-does-not-use-completion-aliases ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/messages"
                 '(:model "x" :messages ((:role "user" :content "hi"))
                   :max_tokens "bad" :n_predict 1.5) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'max_tokens': "
                           "[json.exception.type_error.302] "
                           "type must be number, but is string")))))

(ert-deftest nl-llm-server-stop-array-rejects-nested-values ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion" '(:prompt "hello" :n_predict 1
                                          :stop [[1]]) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'stop': [json.exception.type_error.302] "
                           "type must be string, but is array")))))

(ert-deftest nl-llm-server-responses-stop-array-rejects-nonnumeric-types ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/responses" '(:input "hi" :max_output_tokens 1
                                             :stop [1]) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'stop': [json.exception.type_error.302] "
                           "type must be string, but is number")))))

(ert-deftest nl-llm-server-echo-schema-error-precedes-samplers-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:prompt "hello" :max_tokens 1 :echo "" :samplers [:json-null])
                 nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'echo': [json.exception.type_error.302] "
                           "type must be boolean, but is string")))))

(ert-deftest nl-llm-server-tool-choice-error-precedes-logprob-dependency ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/apply-template"
                 '(:messages ((:role "user" :content "hi"))
                   :tool_choice [] :top_logprobs [:json-null]) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Invalid tool_choice: []"))))

(ert-deftest nl-llm-server-tool-parser-uses-reference-array-dump ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages ((:role "user" :content "hi"))
                   :max_tokens 1 :tools [:json-null]) nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Failed to parse tools: Missing tool type: null; tools = "
                           "[\n  null\n]")))))

(ert-deftest nl-llm-server-n-probs-overrides-logprobs-alias-type-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion"
                 '(:prompt "hello" :n_predict 1 :n_probs 100000
                   :logprobs (:a 1)) nil)))
    (should (= (car route) 200))))

(ert-deftest nl-llm-server-template-rejects-schema-and-grammar-together ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/apply-template"
                 '(:messages ((:role "user" :content "hi"))
                   :json_schema (:a 1) :grammar "abc") nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Cannot use both json_schema and grammar"))))

(ert-deftest nl-llm-server-completions-ignore-json-schema-extra-field ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/completions"
                 '(:prompt "hello" :max_tokens 1 :json_schema (:a 1)) nil)))
    (should (= (car route) 200))))

(ert-deftest nl-llm-server-completion-json-schema-rejects-nonobjects ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion"
                 '(:prompt "hello" :n_predict 1 :json_schema "1") nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   (concat "Field 'json_schema': \"json_schema\": "
                           "JSON schema conversion failed:\n"
                           "JSON schema error at #: schema must be an object")))))

(ert-deftest nl-llm-server-completion-unknown-reasoning-format-is-client-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion"
                 '(:prompt "hello" :n_predict 1 :reasoning_format "") nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Field 'reasoning_format': Unknown reasoning format: "))))

(ert-deftest nl-llm-server-reasoning-format-precedes-echo-type-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/completion"
                 '(:prompt "hello" :n_predict 1 :reasoning_format "abc"
                   :echo ["a"]) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Field 'reasoning_format': Unknown reasoning format: abc"))))

(ert-deftest nl-llm-server-chat-reasoning-format-precedes-top-logprobs-error ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages [(:role "user" :content "hi")]
                   :max_tokens 1 :top_p 100000 :reasoning_format "あ"
                   :top_logprobs 0) nil)))
    (should (= (car route) 500))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Unknown reasoning format: あ"))))

(ert-deftest nl-llm-server-chat-tool-choice-precedes-reasoning-format-type ()
  (let* ((nl-llm-server-backend (nl-llm-server-test-backend 123))
         (route (nl-llm-server--route
                 "POST" "/v1/chat/completions"
                 '(:messages ((:role "user" :content "hi")) :max_tokens 1
                   :tool_choice "" :reasoning_format t) nil)))
    (should (= (car route) 400))
    (should (equal (plist-get (plist-get (cadr route) :error) :message)
                   "Invalid tool_choice: \"\""))))

(ert-run-tests-batch-and-exit)

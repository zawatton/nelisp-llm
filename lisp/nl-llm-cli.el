;;; nl-llm-cli.el --- terminal chat and completion front ends  -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'cl-lib)
(require 'json)
(require 'subr-x)

(cl-defstruct (nl-llm-cli-session (:constructor nl-llm-cli--session-create))
  backend options messages last-generation pending-text pending-media)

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

(defun nl-llm-cli--json-read-file (path)
  "Read and parse JSON from PATH."
  (json-read-from-string (nl-llm-cli--read-file path)))

(defun nl-llm-cli--read-prompt-file (path)
  "Read prompt PATH and remove one final line feed like common/arg.cpp."
  (let ((text (nl-llm-cli--read-file path)))
    (if (and (> (length text) 0)
             (= (aref text (1- (length text))) ?\n))
        (substring text 0 -1)
      text)))

(defun nl-llm-cli--process-escapes (text)
  "Process the backslash escapes in TEXT like common.cpp string_process_escapes."
  (let* ((input (encode-coding-string text 'utf-8-unix t))
         (index 0) (length (length input)) result)
    (while (< index length)
      (let ((char (aref input index)))
        (if (and (= char ?\\) (< (1+ index) length))
            (let ((next (aref input (1+ index))))
              (setq index (+ index 2))
              (cond
               ((= next ?n) (push ?\n result))
               ((= next ?r) (push ?\r result))
               ((= next ?t) (push ?\t result))
               ((or (= next ?\\) (= next ?') (= next ?\"))
                (push next result))
               ((and (= next ?x) (< (+ index 1) length)
                     (let ((hex (substring input index (+ index 2))))
                       (and (string-match-p
                             "\\`\\(?:[ \t\n\r\f\v]*[+-]?[[:xdigit:]]\\|[[:xdigit:]][[:xdigit:]]\\)\\'"
                             hex)
                            (let ((value (string-to-number hex 16)))
                              (push (logand value 255) result)
                              t))))
                (setq index (+ index 2)))
               (t (push ?\\ result) (push next result))))
          (push char result)
          (setq index (1+ index)))))
    (apply #'unibyte-string (nreverse result))))

(defun nl-llm-cli-session-new (backend &optional options)
  "Create a chat session over BACKEND with OPTIONS.

BACKEND is a plist with :render (messages to prompt), :tokenize, :generate
(prompt ids, parameters, token callback), and :detokenize functions."
  (let* ((opts (copy-sequence options))
         (system (or (plist-get opts :system-prompt) ""))
         (file (plist-get opts :prompt-file))
         messages)
    (when (plist-get opts :session-log)
      (let ((coding-system-for-write 'utf-8-unix))
        (write-region "" nil (plist-get opts :session-log) nil 'silent)))
    (when file
      (setq opts (plist-put opts :initial-prompt
                            (nl-llm-cli--read-prompt-file file))))
    (unless (string-empty-p system)
      (push (list :role "system" :content system) messages))
    (nl-llm-cli--session-create :backend backend :options opts :messages messages
                                :pending-media nil)))

(defun nl-llm-cli--clip-reverse-prompt (text marker)
  "Return TEXT truncated before the earliest string in MARKER, when present."
  (let ((markers (if (stringp marker) (list marker) marker))
        position)
    (dolist (candidate markers)
      (when (and (stringp candidate) (not (string-empty-p candidate))
                 (string-match (regexp-quote candidate) text)
                 (or (null position) (< (match-beginning 0) position)))
        (setq position (match-beginning 0))))
    (if position (substring text 0 position) text)))

(defun nl-llm-cli--split-think-tags (text)
  "Split TEXT into :reasoning-content and :content at think tags.
This ports the basic `<think>...</think>' form used by the reference's
DeepSeek legacy chat format. Multiple complete reasoning blocks are joined."
  (let ((position 0) inside reasoning content)
    (while (string-match "</?think>" text position)
      (let ((piece (substring text position (match-beginning 0)))
            (tag (match-string 0 text)))
        (if inside (push piece reasoning) (push piece content))
        (setq inside (equal tag "<think>")
              position (match-end 0))))
    (let ((piece (substring text position)))
      (if inside (push piece reasoning) (push piece content)))
    (list :reasoning-content (mapconcat #'identity (nreverse reasoning) "")
          :content (mapconcat #'identity (nreverse content) ""))))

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

(defun nl-llm-cli--stage-text-file (session path)
  "Stage PATH's text and reference header in SESSION; return non-nil on success."
  (condition-case nil
      (let ((block (concat "--- File: " path " ---\n"
                           (nl-llm-cli--read-file path))))
        (setf (nl-llm-cli-session-pending-text session)
              (concat (or (nl-llm-cli-session-pending-text session) "") block))
        t)
    (file-error nil)))

(defun nl-llm-cli--append-session-log (session text)
  "Append TEXT to SESSION's output log when it has one."
  (let ((path (plist-get (nl-llm-cli-session-options session) :session-log)))
    (when path
      (let ((coding-system-for-write 'utf-8-unix))
        (write-region text nil path t 'silent)))))

(defun nl-llm-cli--walk-files (directory)
  "Return regular files below DIRECTORY without launching a process."
  (let (files)
    (dolist (path (directory-files directory t nil t))
      (let ((name (file-name-nondirectory path)))
        (unless (member name '("." ".."))
          (cond ((and (file-directory-p path) (not (file-symlink-p path)))
                 (setq files (nconc files (nl-llm-cli--walk-files path))))
                ((file-regular-p path) (push path files))))))
    (nreverse files)))

(defun nl-llm-cli--glob-class-match-p (char pattern start end)
  "Return whether CHAR matches PATTERN class bytes between START and END."
  (let ((negated (and (< start end) (eq (aref pattern start) ?!)))
        (matched nil))
    (when negated (setq start (1+ start)))
    (when (and (< start end) (memq (aref pattern start) '(?\] ?-)))
      (setq matched (= char (aref pattern start)) start (1+ start)))
    (while (and (< start end) (not matched))
      (if (and (< (+ start 2) end) (eq (aref pattern (1+ start)) ?-)
               (not (eq (aref pattern (+ start 2)) ?\])))
          (let ((low (aref pattern start)) (high (aref pattern (+ start 2))))
            (setq matched (and (<= low char) (<= char high)) start (+ start 3)))
        (setq matched (= char (aref pattern start)) start (1+ start))))
    (if negated (not matched) matched)))

(defun nl-llm-cli--glob-match-p (pattern text)
  "Match TEXT against PATTERN with b13726's recursive glob semantics."
  (let ((plen (length pattern)) (tlen (length text)))
    (cl-labels
        ((match (pi ti depth)
           (if (>= depth 128) nil
             (catch 'result
               (while (< pi plen)
                 (let ((char (aref pattern pi)))
                   (cond
                    ((and (eq char ?*) (< (1+ pi) plen)
                          (eq (aref pattern (1+ pi)) ?*))
                     (let ((next (+ pi 2)) (index ti))
                       (while (<= index tlen)
                         (when (match next index (1+ depth))
                           (throw 'result t))
                         (if (= index tlen) (throw 'result nil)
                           (setq index (1+ index))))))
                    ((eq char ?*)
                     (let ((next (1+ pi)) (index ti))
                       (while (and (< index tlen) (not (eq (aref text index) ?/)))
                         (when (match next index (1+ depth))
                           (throw 'result t))
                         (setq index (1+ index)))
                       (throw 'result (match next index (1+ depth)))))
                    ((and (eq char ??) (< ti tlen) (not (eq (aref text ti) ?/)))
                     (setq pi (1+ pi) ti (1+ ti)))
                    ((eq char ?\[)
                     (let ((end (1+ pi)))
                       (when (and (< end plen) (memq (aref pattern end) '(?\] ?-)))
                         (setq end (1+ end)))
                       (while (and (< end plen) (not (eq (aref pattern end) ?\])))
                         (setq end (1+ end)))
                       (if (< end plen)
                           (progn
                             (unless (and (< ti tlen)
                                          (nl-llm-cli--glob-class-match-p
                                           (aref text ti) pattern (1+ pi) end))
                               (throw 'result nil))
                             (setq pi (1+ end) ti (1+ ti)))
                         (unless (and (< ti tlen) (eq (aref text ti) ?\[))
                           (throw 'result nil))
                         (setq pi (1+ pi) ti (1+ ti)))))
                    (t
                     (unless (and (< ti tlen) (= char (aref text ti)))
                       (throw 'result nil))
                     (setq pi (1+ pi) ti (1+ ti))))))
               (= ti tlen)))))
      (match 0 0 0))))

(defun nl-llm-cli--glob-root (pattern)
  "Return (ROOT . MATCH-PATTERN) for reference-style glob PATTERN.
ROOT is the literal directory prefix before the last slash preceding a
glob metacharacter, or `default-directory' when there is no such prefix."
  (let* ((start (string-match "[!*?\\[]" pattern))
         (slash (and start (> start 0)
                     (cl-position ?/ pattern :end start :from-end t)))
         (prefix (and slash (substring pattern 0 slash))))
    (if prefix
        (let ((root prefix)
              (match-pattern (substring pattern (+ (length prefix) 1))))
          (when (and (not (eq system-type 'windows-nt))
                     (string-prefix-p "~" root))
            (setq root (expand-file-name root)))
          (cons (expand-file-name root default-directory) match-pattern))
      (cons default-directory pattern))))

(defun nl-llm-cli-session-turn (session user-text &optional callback suppress-user-log)
"Generate one turn for USER-TEXT in SESSION and return display text.

CALLBACK, when non-nil, receives each generated token id. When
SUPPRESS-USER-LOG is non-nil, omit the replayed user text from the session
log, as the `/regen' command does in the reference CLI."
  (let* ((backend (nl-llm-cli-session-backend session))
         (options (nl-llm-cli-session-options session))
         (messages (nl-llm-cli-session-messages session))
         (initial (plist-get options :initial-prompt))
         (pending (nl-llm-cli-session-pending-text session))
         (user (concat (or pending "") (if initial (concat initial user-text) user-text)))
         (history (append (reverse (copy-sequence messages))
                          (list (append (list :role "user" :content user)
                                        (and (nl-llm-cli-session-pending-media session)
                                             (list :media
                                                   (nl-llm-cli-session-pending-media
                                                    session)))))))
         (prompt (nl-llm-cli--call backend :render history))
         (prompt-ids (nl-llm-cli--call backend :tokenize prompt))
         (marker-value (or (plist-get options :reverse-prompt)
                           (plist-get options :antiprompt)))
         (markers (if (stringp marker-value) (list marker-value) marker-value))
         (marker-length (let ((maximum 0))
                          (dolist (candidate markers maximum)
                            (when (stringp candidate)
                              (setq maximum (max maximum (length candidate)))))))
         reverse-stop (tail "")
         generated-reversed
         (on-token (lambda (token &rest _metadata)
                     (let* ((token-ids (if (listp token) token (list token)))
                            (piece (nl-llm-cli--call backend :detokenize token-ids))
                            (window (concat tail piece)))
                       (dolist (id token-ids) (push id generated-reversed))
                       (when callback (funcall callback token))
                       (let ((matched nil))
                         (dolist (candidate markers)
                           (when (and (stringp candidate)
                                      (not (string-empty-p candidate))
                                      (string-match-p
                                       (regexp-quote candidate) window))
                             (setq matched t)))
                         (when matched
                           (setq reverse-stop t)
                           (throw 'nl-llm-cli--reverse-stop nil)))
                       (when (> marker-length 1)
                         (setq tail (substring window
                                               (max 0 (- (length window)
                                                         (1- marker-length)))))))))
         (generation (catch 'nl-llm-cli--reverse-stop
                       (nl-llm-cli--call backend :generate
                                         prompt-ids options on-token)))
         (generation (or generation
                         (and reverse-stop '(:stop-reason "reverse-prompt"))))
         (ids (nreverse generated-reversed))
         (raw (nl-llm-cli--call backend :detokenize ids))
         (raw (nl-llm-cli--clip-reverse-prompt
               raw (plist-get options :reverse-prompt)))
         (parts (nl-llm-cli--split-think-tags raw))
         (structured-reasoning
          (and (listp generation)
               (plist-member generation :reasoning-content)))
         (reasoning (if structured-reasoning
                        (or (plist-get generation :reasoning-content) "")
                      (plist-get parts :reasoning-content)))
         (content (if (and structured-reasoning
                           (plist-member generation :content)
                           (stringp (plist-get generation :content)))
                      (plist-get generation :content)
                    (if structured-reasoning raw
                      (plist-get parts :content))))
         (shown (nl-llm-cli--display-text
                 session (if (plist-get options :show-reasoning)
                             (concat reasoning content) content))))
    (setf (nl-llm-cli-session-pending-text session) nil)
    (setf (nl-llm-cli-session-pending-media session) nil)
    (when initial
      (setf (nl-llm-cli-session-options session)
            (plist-put options :initial-prompt nil)))
    (setf (nl-llm-cli-session-messages session)
          (cons (list :role "assistant" :content content
                      :reasoning-content reasoning)
                (cons (list :role "user" :content user) messages))
          (nl-llm-cli-session-last-generation session) generation)
    (let ((path (plist-get options :session-log)))
      (when path
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region
           (format "%sAssistant:\n%s%s%s\n"
                   (if suppress-user-log ""
                     (format "User:\n%s\n\n" user))
                   (if (string-empty-p reasoning) ""
                     (concat "[Start thinking]\n\n" reasoning
                             "[End thinking]\n\n"))
                   content (if (string-suffix-p "\n" content) "" "\n"))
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
   ((string-prefix-p "/exit" input) :quit)
   ((string-prefix-p "/clear" input)
    (setf (nl-llm-cli-session-messages session)
          (let ((system (cl-find "system" (nl-llm-cli-session-messages session)
                                 :key (lambda (m) (plist-get m :role))
                                 :test #'equal)))
            (and system (list system)))
          (nl-llm-cli-session-pending-text session) nil)
    (setf (nl-llm-cli-session-pending-media session) nil)
    (funcall writer "Chat history cleared.") t)
   ((string-prefix-p "/regen" input)
    (let ((messages (nl-llm-cli-session-messages session)))
      (if (and (consp (cdr messages))
               (equal (plist-get (car messages) :role) "assistant")
               (equal (plist-get (cadr messages) :role) "user"))
          (let ((user (plist-get (cadr messages) :content)))
            (setf (nl-llm-cli-session-messages session) (cddr messages))
            (funcall writer (nl-llm-cli-session-turn session user nil t))
            t)
        (funcall writer "No message to regenerate.") t)))
   ((string-prefix-p "/read " input)
    (let ((path (string-trim (substring input 6))))
      (if (nl-llm-cli--stage-text-file session path)
          (progn
            (nl-llm-cli--append-session-log
             session (format "User: Added text file: %s\n" path))
            (funcall writer (format "Loaded text from '%s'" path)))
        (funcall writer (format "file does not exist or cannot be opened: '%s'" path))))
    t)
   ((or (string-prefix-p "/image " input)
        (string-prefix-p "/audio " input)
        (string-prefix-p "/video " input))
    (let* ((kind (substring input 1 6))
           (path (string-trim (substring input 7)))
           (key (intern (concat ":encode-" kind)))
           (encoder (plist-get (nl-llm-cli-session-backend session) key)))
      (if (not (file-readable-p path))
          (funcall writer (format "file does not exist or cannot be opened: '%s'" path))
        (unless (functionp encoder)
          (error "Backend lacks %s hook for %s command" key kind))
        (let ((encoded (funcall encoder path)))
          (setf (nl-llm-cli-session-pending-media session)
                (append (nl-llm-cli-session-pending-media session)
                        (list (list :type kind :path path :encoded encoded))))
          (nl-llm-cli--append-session-log
           session (format "User: Added media: %s\n" path))
          (funcall writer (format "Loaded media from '%s'" path))))
    t))
   ((string-prefix-p "/glob " input)
    (let* ((pattern (string-trim (substring input 6)))
           (root-and-pattern (nl-llm-cli--glob-root pattern))
           (root (car root-and-pattern))
           (match-pattern (cdr root-and-pattern))
           (count 0))
      (catch 'limit
        (dolist (path (condition-case nil (nl-llm-cli--walk-files root)
                        (file-error nil)))
          (let ((relative (file-relative-name path root)))
            (when (nl-llm-cli--glob-match-p match-pattern relative)
              (if (nl-llm-cli--stage-text-file session path)
                  (progn
                    (nl-llm-cli--append-session-log
                     session (format "User: Added text file: %s\n" path))
                    (funcall writer (format "Loaded text from '%s'" path)))
                (funcall writer
                         (format "file does not exist or cannot be opened: '%s'" path)))
              (setq count (1+ count))
              (when (>= count 100)
                (funcall writer "Maximum number of globbed files allowed (100) reached.")
                (throw 'limit t))))))
    t))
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
  "Run plain completion for PROMPT using BACKEND and return a result plist.

Stop at the earliest configured `:reverse-prompt' or `:antiprompt' marker."
  (let* ((prompt-ids (nl-llm-cli--call backend :tokenize prompt))
         (marker-value (or (plist-get parameters :reverse-prompt)
                           (plist-get parameters :antiprompt)))
         (markers (if (stringp marker-value) (list marker-value) marker-value))
         (marker-length (let ((maximum 0))
                          (dolist (candidate markers maximum)
                            (when (stringp candidate)
                              (setq maximum (max maximum (length candidate)))))))
         (tail "") reverse-stop
         generated-reversed
         (on-token (lambda (token &rest _metadata)
                     (let* ((ids (if (listp token) token (list token)))
                            (piece (nl-llm-cli--call backend :detokenize ids))
                            (window (concat tail piece))
                            (matched nil))
                       (dolist (id ids) (push id generated-reversed))
                       (when callback (funcall callback token))
                       (dolist (candidate markers)
                         (when (and (stringp candidate)
                                    (not (string-empty-p candidate))
                                    (string-match-p (regexp-quote candidate) window))
                           (setq matched t)))
                       (when matched
                         (setq reverse-stop t)
                         (throw 'nl-llm-cli--complete-reverse-stop nil))
                       (when (> marker-length 1)
                         (setq tail (substring window
                                               (max 0 (- (length window)
                                                         (1- marker-length)))))))))
         (generation (catch 'nl-llm-cli--complete-reverse-stop
                       (nl-llm-cli--call backend :generate prompt-ids
                                         parameters on-token)))
         (generation (or generation
                         (and reverse-stop '(:stop-reason "reverse-prompt"))))
         (ids (nreverse generated-reversed))
         (text (nl-llm-cli--call backend :detokenize ids)))
    (list :text (nl-llm-cli--clip-reverse-prompt text marker-value)
          :token-ids ids :generation generation)))

(defun nl-llm-cli--f32-le-at (bytes offset)
  "Decode one little-endian IEEE f32 in BYTES at OFFSET."
  (when (> (+ offset 4) (length bytes))
    (error "Truncated f32 logits at byte %d" offset))
  (let* ((bits (+ (aref bytes offset)
                  (ash (aref bytes (+ offset 1)) 8)
                  (ash (aref bytes (+ offset 2)) 16)
                  (ash (aref bytes (+ offset 3)) 24)))
         (sign (if (/= 0 (logand bits #x80000000)) -1.0 1.0))
         (exponent (logand (ash bits -23) 255))
         (fraction (logand bits #x7fffff)))
    (when (= exponent 255) (error "Non-finite value in f32 logits"))
    (* sign (if (= exponent 0)
                (* fraction (expt 2.0 -149))
              (* (+ 1.0 (/ fraction 8388608.0))
                 (expt 2.0 (- exponent 127)))))))

(defun nl-llm-cli--logit-row-values (row)
  "Return ROW as a vector of numbers, decoding packed little-endian f32."
  (cond
   ((stringp row)
    (unless (= (% (length row) 4) 0)
      (error "f32 logits byte count is not divisible by four"))
    (let ((count (/ (length row) 4)) (values nil) (index 0))
      (while (< index count)
        (push (nl-llm-cli--f32-le-at row (* index 4)) values)
        (setq index (1+ index)))
      (vconcat (nreverse values))))
   ((vectorp row) row)
   ((and (consp row) (numberp (car row))) (vconcat row))
   (t (error "Unsupported logits row: %S" row))))

(defun nl-llm-cli-log-softmax (row token-id)
  "Return natural log probability of TOKEN-ID in logits ROW.

ROW may be numbers or a packed little-endian f32 string. The stable
log-sum-exp calculation is linear in vocabulary size."
  (let* ((values (nl-llm-cli--logit-row-values row))
         (length (length values))
         (maximum nil)
         (sum 0.0))
    (unless (and (integerp token-id) (<= 0 token-id) (< token-id length))
      (error "Token id %S outside logits vocabulary of size %d" token-id length))
    (dotimes (index length)
      (let ((value (aref values index)))
        (setq maximum (if maximum (max maximum value) value))))
    (dotimes (index length)
      (setq sum (+ sum (exp (- (aref values index) maximum)))))
    (- (aref values token-id) maximum (log sum))))

(defun nl-llm-cli-perplexity (backend token-ids)
  "Compute reference-style perplexity for TOKEN-IDS from BACKEND :logits.

The backend returns one vocabulary row per input position. Position i scores
token i+1, matching `tools/perplexity/perplexity.cpp'."
  (let* ((rows (nl-llm-cli--call backend :logits token-ids))
         (rows (if (vectorp rows) rows (vconcat rows)))
         (ids (if (vectorp token-ids) token-ids (vconcat token-ids)))
         (count (1- (length ids)))
         (nll 0.0)
         (nll2 0.0))
    (when (< count 1) (error "Perplexity requires at least two token ids"))
    (when (< (length rows) count) (error "Backend returned too few logits rows"))
    (dotimes (position count)
      (let ((loss (- (nl-llm-cli-log-softmax
                      (aref rows position) (aref ids (1+ position))))))
        (setq nll (+ nll loss)
              nll2 (+ nll2 (* loss loss)))))
    (let* ((mean (/ nll count))
           (variance (- (/ nll2 count) (* mean mean)))
           (log-ppl-error (and (> variance 0)
                               (sqrt (/ variance (1- count)))))
           (perplexity (exp mean)))
      (list :perplexity perplexity :tokens count
            :negative-log-likelihood nll
            :negative-log-likelihood-square-sum nll2
            :log-perplexity-error log-ppl-error
            :perplexity-error (and log-ppl-error (* perplexity log-ppl-error))))))

(defun nl-llm-cli-perplexity-report (result)
  "Format the reference final estimate line from aggregate perplexity RESULT."
  (let* ((count (plist-get result :tokens))
         (mean (/ (plist-get result :negative-log-likelihood) count))
         (variance (- (/ (plist-get result :negative-log-likelihood-square-sum)
                         count)
                      (* mean mean))))
    (if (> variance 0)
        (format "Final estimate: PPL = %.4f +/- %.5f\n"
                (exp mean) (* (sqrt (/ variance (1- count))) (exp mean)))
      "Unexpected negative standard deviation of log(prob)\n")))

(defun nl-llm-cli-perplexity-chunk-report (chunk-index token-offset nll nll2 count
                                                       output-type)
  "Format one reference perplexity chunk line.
CHUNK-INDEX is one-based for OUTPUT-TYPE zero; TOKEN-OFFSET is used otherwise."
  (let ((mean (/ nll count)))
    (if (= output-type 0)
        (format "[%d]%.4f," chunk-index (exp mean))
      (let ((uncertainty (- (/ nll2 count) (* mean mean))))
        (when (> uncertainty 0)
          (setq uncertainty (sqrt (/ uncertainty (1- count)))))
        (format "%8d  %.4f  %4f  %4f\n"
                token-offset (exp mean) mean uncertainty)))))

(defun nl-llm-cli-perplexity-strided (backend token-ids context-size stride
                                              &optional chunk-limit output-type)
  "Evaluate overlapping CONTEXT-SIZE windows with reference STRIDE scoring.

BACKEND supplies :logits for each window.  CHUNK-LIMIT nil evaluates every
window; OUTPUT-TYPE selects the reference progress line format.  The result
contains the aggregate moments, per-token histories, chunk reports, and final
reference estimate."
  (let* ((ids (if (vectorp token-ids) token-ids (vconcat token-ids)))
         (token-count (length ids))
         (history-logits (make-vector token-count 0.0))
         (history-probs (make-vector token-count 0.0))
         (max-chunks (if (> stride 0)
                         (/ (+ (- token-count context-size) stride -1) stride)
                       0))
         (chunks (if (and chunk-limit (>= chunk-limit 0))
                     (min chunk-limit max-chunks) max-chunks))
         (nll 0.0) (nll2 0.0) (count 0) reports)
    (cond
     ((or (< context-size 2) (< token-count (* 2 context-size)))
      (list :perplexity 0.0 :tokens 0 :logit-history history-logits
            :probability-history history-probs :chunks nil))
     ((<= stride 0)
      (list :perplexity -1.0 :tokens 0 :logit-history history-logits
            :probability-history history-probs :chunks nil))
     (t
      (dotimes (chunk chunks)
      (let* ((start (* chunk stride))
             (window (cl-subseq ids start (+ start context-size)))
             (rows (nl-llm-cli--call backend :logits window))
             (rows (if (vectorp rows) rows (vconcat rows)))
             (first (- context-size stride 1)))
        (when (or (< first 0) (>= first context-size))
          (error "Reference stride scoring requires stride below context size"))
        (when (< (length rows) context-size)
          (error "Backend returned too few logits rows for perplexity window"))
        (let ()
          (dotimes (offset stride)
            (let* ((position (+ first offset))
                   (token-index (+ start position 1))
                   (row (nl-llm-cli--logit-row-values (aref rows position)))
                   (ll (nl-llm-cli-log-softmax row (aref ids token-index)))
                   (prob (exp ll))
                   (loss (- ll)))
              (aset history-logits token-index (aref row (aref ids token-index)))
              (aset history-probs token-index prob)
              (setq nll (+ nll loss) nll2 (+ nll2 (* loss loss))
                    count (1+ count))))
          (push (if (= output-type 0)
                    (format "[%d]%.4f," (1+ chunk) (exp (/ nll count)))
                  (format "%8d  %.4f\n" start (exp (/ nll count))))
                reports))))
      (let* ((result (list :perplexity (exp (/ nll count)) :tokens count
                           :negative-log-likelihood nll
                           :negative-log-likelihood-square-sum nll2
                           :logit-history history-logits
                           :probability-history history-probs
                           :chunks (nreverse reports)))
             (result (plist-put result :report
                                (nl-llm-cli-perplexity-report result))))
        result)))))

(defun nl-llm-cli-score-continuation (backend prompt continuation)
  "Return log likelihood and token count of CONTINUATION after PROMPT."
  (let* ((prompt-ids (nl-llm-cli--call backend :tokenize prompt))
         (continuation-ids (nl-llm-cli--call backend :tokenize continuation))
         (ids (vconcat prompt-ids continuation-ids))
         (rows (nl-llm-cli--call backend :logits ids))
         (rows (if (vectorp rows) rows (vconcat rows)))
         (first (max 0 (1- (length prompt-ids))))
         (last (1- (length ids)))
         (score 0.0))
    (when (<= (length continuation-ids) 0)
      (error "Continuation tokenizes to an empty sequence"))
    (dotimes (index (- last first))
      (let ((position (+ first index)))
        (setq score (+ score (nl-llm-cli-log-softmax
                              (aref rows position) (aref ids (1+ position)))))))
    (list :log-likelihood score :tokens (length continuation-ids))))

(defun nl-llm-cli-multiple-choice (backend prompt choices answer)
  "Score CHOICES after PROMPT and return selected index and correctness.
The reference selects by mean log likelihood per token."
  (when (or (string-empty-p prompt) (null choices))
    (error "Multiple-choice task needs a question and answers"))
  (let* ((sequences (mapcar (lambda (choice)
                              (when (string-empty-p choice)
                                (error "Multiple-choice answer is empty"))
                              (nl-llm-cli--call backend :tokenize
                                                (concat prompt " " choice)))
                            choices))
         (common 0) scores (index 0) (best-index nil) (best-score nil))
    (while (and (cl-every (lambda (ids) (< common (length ids))) sequences)
                (cl-every (lambda (ids)
                            (= (nth common ids) (nth common (car sequences))))
                          (cdr sequences)))
      (setq common (1+ common)))
    (dolist (ids sequences)
      (let* ((rows (nl-llm-cli--call backend :logits (vconcat ids)))
             (rows (if (vectorp rows) rows (vconcat rows)))
             (count (- (length ids) common))
             (value 0.0))
        (dotimes (offset count)
          (let ((target (+ common offset)))
            (setq value (+ value (nl-llm-cli-log-softmax
                                  (aref rows (max 0 (1- target)))
                                  (nth target ids))))))
        (let ((selection-score (if (> count 0) (/ value count) 0.0)))
          (push (list :log-likelihood value :tokens count
                      :selection-score selection-score) scores)
          (when (or (null best-score) (> selection-score best-score))
            (setq best-score selection-score best-index index)))
        (setq index (1+ index))))
    (list :selected best-index :correct (equal best-index answer)
          :scores (nreverse scores) :common-prefix common)))

(defun nl-llm-cli-hellaswag (backend prompt endings answer)
  "Score HellaSwag ENDINGS by reference mean log likelihood per token."
  (append (list :task 'hellaswag)
          (nl-llm-cli-multiple-choice backend prompt endings answer)))

(defun nl-llm-cli-winogrande (backend prompt choices answer)
  "Score WinoGrande CHOICES by reference mean log likelihood per token."
  (append (list :task 'winogrande)
          (nl-llm-cli-multiple-choice backend prompt choices answer)))

(defun nl-llm-cli-hellaswag-score-task (backend task)
  "Score one parsed HellaSwag TASK with BACKEND."
  (let* ((context (plist-get task :context))
         (endings (plist-get task :endings))
         (sequences (mapcar (lambda (ending)
                              (nl-llm-cli--call backend :tokenize
                                                (concat context " " ending)))
                            endings))
         (common 0) scores)
    (while (and (cl-every (lambda (ids) (< common (length ids))) sequences)
                (cl-every (lambda (ids) (= (nth common ids) (nth common (car sequences))))
                          (cdr sequences)))
      (setq common (1+ common)))
    (dolist (ids sequences)
      (let* ((rows (nl-llm-cli--call backend :logits (vconcat ids)))
             (rows (if (vectorp rows) rows (vconcat rows)))
             (count (max 0 (- (length ids) common)))
             (score 0.0))
        (dotimes (offset count)
          (let ((target (+ common offset)))
            (setq score (+ score (nl-llm-cli-log-softmax
                                  (aref rows (1- target)) (nth target ids))))))
        (push (list :log-likelihood score :tokens count
                    :selection-score (if (> count 0) (/ score count) 0.0))
              scores)))
    (setq scores (nreverse scores))
    (let ((best 0) (best-score (plist-get (car scores) :selection-score)))
      (cl-loop for score in (cdr scores) for index from 1
               when (> (plist-get score :selection-score) best-score)
               do (setq best index best-score (plist-get score :selection-score)))
      (list :task 'hellaswag :selected best
            :correct (equal best (plist-get task :label))
            :scores scores :common-prefix common))))

(defun nl-llm-cli-winogrande-score-task (backend task)
  "Score one parsed WinoGrande TASK with BACKEND."
  (let* ((prefix (plist-get task :prefix))
         (suffix (plist-get task :suffix))
         (choices (plist-get task :choices))
         (sequences
          (mapcar (lambda (choice)
                    (nl-llm-cli--call backend :tokenize
                                      (concat prefix choice suffix)))
                  choices))
         (first-ids (car sequences))
         (second-ids (cadr sequences))
         (common 0) scores)
    (while (and (< common (length first-ids))
                (< common (length second-ids))
                (= (nth common first-ids) (nth common second-ids)))
      (setq common (1+ common)))
    (dolist (choice (list (car choices) (cadr choices)))
      (let* ((ids (pop sequences))
             (base (length (nl-llm-cli--call backend :tokenize
                                             (concat prefix choice))))
             (skip-choice (and (> (- (length first-ids) common) 3)
                               (> (- (length second-ids) common) 3)))
             (start (if skip-choice base common))
             (last (if (> (- (length ids) start) 1) 1 0))
             (rows (nl-llm-cli--call backend :logits (vconcat ids)))
             (rows (if (vectorp rows) rows (vconcat rows)))
             (end (- (length ids) last))
             (score 0.0)
             (count (max 0 (- end start))))
        (dotimes (offset count)
          (let* ((target (+ start offset))
                 (position (1- target)))
            (setq score (+ score (nl-llm-cli-log-softmax
                                  (aref rows position) (nth target ids))))))
        (push (list :log-likelihood score :tokens count
                    :selection-score (if (> count 0) (/ score count) 0.0))
              scores)))
    (setq scores (nreverse scores))
    (let* ((first-score (plist-get (car scores) :selection-score))
           (second-score (plist-get (cadr scores) :selection-score))
           (selected (if (> first-score second-score) 0 1))
           (answer (plist-get task :answer)))
      (list :task 'winogrande :selected selected :correct (equal selected answer)
            :scores scores :common-prefix common))))

(defun nl-llm-cli-read-hellaswag (text)
  "Read reference six-line HellaSwag records from TEXT."
  (let ((lines (split-string (replace-regexp-in-string "\r" "" text) "\n"))
        tasks)
    (when (and lines (string-empty-p (car (last lines))))
      (setq lines (butlast lines)))
    (unless (= (% (length lines) 6) 0)
      (user-error "HellaSwag data line count is not a multiple of six"))
    (while lines
      (let* ((context (pop lines))
             (label-text (pop lines))
             (endings (list (pop lines) (pop lines) (pop lines) (pop lines))))
        (unless (string-match-p "\\`[0-3]\\'" label-text)
          (user-error "Invalid HellaSwag label: %s" label-text))
        (push (list :context context :label (string-to-number label-text)
                    :endings endings)
              tasks)))
    (nreverse tasks)))

(defun nl-llm-cli--csv-fields (line)
  "Parse one comma separated LINE with quoted fields and escaped quotes."
  (let ((index 0) (length (length line)) quoted field fields)
    (while (< index length)
      (let ((char (aref line index)))
        (cond
         ((= char ?\")
          (cond
           (quoted
            (if (and (< (1+ index) length)
                     (= (aref line (1+ index)) ?\"))
                (progn (push ?\" field) (setq index (1+ index)))
              (setq quoted nil)))
           (field (push ?\" field))
           (t (setq quoted t))))
         ((and (= char ?,) (not quoted))
          (push (apply #'string (nreverse field)) fields)
          (setq field nil))
         (t (push char field))))
      (setq index (1+ index)))
    (push (apply #'string (nreverse field)) fields)
    (nreverse fields)))

(defun nl-llm-cli-read-winogrande (text)
  "Read reference WinoGrande five-field CSV records from TEXT."
  (let ((lines (split-string (replace-regexp-in-string "\r" "" text) "\n"))
        tasks)
    (when (and lines (string-empty-p (car (last lines))))
      (setq lines (butlast lines)))
    (dolist (line lines (nreverse tasks))
      (let ((fields (nl-llm-cli--csv-fields line)))
        (when (< (length fields) 5)
          (user-error "WinoGrande row has fewer than five fields"))
        (let* ((sentence (nth 1 fields))
               (separator (string-match "_" sentence))
               (answer-text (nth 4 fields)))
          (unless separator (user-error "WinoGrande sentence has no blank"))
          (unless (member answer-text '("1" "2"))
            (user-error "Invalid WinoGrande answer: %s" answer-text))
          (push (list :index (car fields)
                      :prefix (substring sentence 0 separator)
                      :suffix (substring sentence (1+ separator))
                      :choices (list (nth 2 fields) (nth 3 fields))
                      :answer (1- (string-to-number answer-text)))
                tasks))))))

(defconst nl-llm-cli--expf-fractional-scales
  (let ((scales (make-vector 32 0.0)))
    (let ((index 0))
      (while (< index 32)
        (aset scales index (expt 2.0 (/ index 32.0)))
        (setq index (1+ index))))
    scales)
  "Binary64 expf reduction scales for the low five exponent bits.")

(defconst nl-llm-cli--expf-power-scales
  (let ((scales (make-vector 151 0.0)))
    (let ((index 0))
      (while (< index 151)
        (aset scales index (expt 2.0 (- index 150)))
        (setq index (1+ index))))
    scales)
  "Binary64 expf reduction scales for exponents from -150 through zero.")

(defun nl-llm-cli--expf (value)
  "Return the reference libm binary32 exponential of VALUE.
The reduction uses 32 table intervals and the same cubic approximation used
by the reference host's expf; the final result is rounded to binary32."
  (if (< value -103.97207641601562)
      0.0
    (let* ((z (* 46.166241308446828 value))
           (lower (floor z))
           (fraction (- z lower))
           (index-integer
            (cond ((< fraction 0.5) lower)
                  ((> fraction 0.5) (1+ lower))
                  ((zerop (% lower 2)) lower)
                  (t (1+ lower))))
           (remainder (- z index-integer))
           (index (mod index-integer 32))
           (scale-exponent (floor index-integer 32))
           (scale (* (if (and (<= -150 scale-exponent) (<= scale-exponent 0))
                         (aref nl-llm-cli--expf-power-scales
                               (+ scale-exponent 150))
                       (expt 2.0 scale-exponent))
                     (aref nl-llm-cli--expf-fractional-scales index)))
           (poly-a (+ (* 1.6938359250920212e-6 remainder)
                      0.00023459809789509004))
           (remainder-square (* remainder remainder))
           (poly-b (+ (* 0.021660849396613134 remainder) 1.0))
           (poly (+ (* poly-a remainder-square) poly-b)))
      (nl-llm-cli--float32-round (* poly scale)))))

(defun nl-llm-cli-kl-divergence (base-row test-row)
  "Return KL(base || test) for two logit rows."
  (let* ((base (nl-llm-cli--logit-row-values base-row))
         (test (nl-llm-cli--logit-row-values test-row))
         (length (length base))
         (base-max nil) (test-max nil)
         (base-sum 0.0) (test-sum 0.0) (result 0.0))
    (unless (= length (length test)) (error "KL rows have different vocabularies"))
    (when (= length 0) (error "KL rows are empty"))
    (dotimes (index length)
      (setq base-max (if base-max (max base-max (aref base index)) (aref base index))
            test-max (if test-max (max test-max (aref test index)) (aref test index))))
    (dotimes (index length)
      (setq base-sum (+ base-sum (exp (- (aref base index) base-max)))
            test-sum (+ test-sum (exp (- (aref test index) test-max)))))
    (let ((base-log-z (+ base-max (log base-sum)))
          (test-log-z (+ test-max (log test-sum))))
      (dotimes (index length)
        (let* ((log-p (- (aref base index) base-log-z))
               (p (exp log-p))
               (log-q (- (aref test index) test-log-z)))
          (setq result (+ result (* p (- log-p log-q)))))))
    result))

(defun nl-llm-cli-kl-decode-base-row (packed)
  "Decode one b13726 quantized base log-probability row from PACKED bytes.
The first two little-endian f32 values are scale and minimum; following
little-endian u16 codes expand to `scale * code + minimum'."
  (when (< (length packed) 10)
    (error "Truncated quantized KL base row"))
  (when (/= (% (- (length packed) 8) 2) 0)
    (error "Malformed quantized KL base row size"))
  (let* ((scale (nl-llm-cli--f32-le-at packed 0))
         (minimum (nl-llm-cli--f32-le-at packed 4))
         (count (/ (- (length packed) 8) 2))
         (values (make-vector count 0.0)))
    (dotimes (index count)
      (let* ((offset (+ 8 (* index 2)))
             (code (+ (aref packed offset)
                      (ash (aref packed (1+ offset)) 8))))
        (aset values index
              (nl-llm-cli--float32-round
               (+ (nl-llm-cli--float32-round (* scale code)) minimum)))))
    values))

(defun nl-llm-cli-kl-divergence-from-base-logprobs (base-packed test-row)
  "Return b13726 KL(base || test) for quantized BASE-PACKED and TEST-ROW.
BASE-PACKED contains normalized base log probabilities in the reference's
scale/minimum/u16 representation."
  (let* ((base (nl-llm-cli-kl-decode-base-row base-packed))
         (test (nl-llm-cli--logit-row-values test-row))
         (count (length base))
         (maximum nil) (sum 0.0) (result 0.0))
    (unless (= count (length test))
      (error "KL rows have different vocabularies"))
    (when (= count 0) (error "KL rows are empty"))
    (dotimes (index count)
      (let ((value (nl-llm-cli--float32-round (aref test index))))
        (setq maximum (if maximum (max maximum value) value))))
    (dotimes (index count)
      (setq sum (+ sum (nl-llm-cli--expf
                        (nl-llm-cli--float32-round
                         (- (nl-llm-cli--float32-round (aref test index))
                            maximum))))))
    (let* ((log-sum-exp (nl-llm-cli--float32-round (log sum)))
           (max-log-z (nl-llm-cli--float32-round (+ maximum log-sum-exp))))
      (dotimes (index count)
        (let ((base-log-prob (aref base index)))
          (when (> base-log-prob -16.0)
            (let* ((probability (nl-llm-cli--expf base-log-prob))
                   (log-ratio
                    (nl-llm-cli--float32-round
                     (+ (nl-llm-cli--float32-round
                         (- base-log-prob
                            (nl-llm-cli--float32-round (aref test index))))
                        max-log-z)))
                   (term (nl-llm-cli--float32-round (* probability log-ratio))))
              (setq result (+ result term)))))))
    result))

(defun nl-llm-cli-wilson-interval (correct total &optional z)
  "Return the reference Wilson score interval for CORRECT of TOTAL cases.
Z defaults to 1.96, as in `examples/llama-eval/llama-eval.py'."
  (if (= total 0)
      '(0.0 1.0)
    (let* ((z (or z 1.96))
           (p (/ (float correct) total))
           (z2 (/ (* z z) total))
           (denominator (+ 1.0 z2))
           (center (/ (+ p (/ z2 2.0)) denominator))
           (margin (/ (* z (sqrt (/ (+ (* p (- 1.0 p)) (/ z2 4.0)) total)))
                      denominator)))
      (list (- center margin) (+ center margin)))))

(cl-defstruct (nl-llm-cli-eval-state
               (:constructor nl-llm-cli--eval-state-create))
  dataset-type sampling-config model-name output-file dataset cases correct tasks all-tasks processed
  total total-time task-state-data)

(defun nl-llm-cli-eval-state-new (dataset-type &optional sampling-config model-name dataset output-file)
  "Create evaluation state for DATASET-TYPE with optional configuration.

This state layer does not load datasets or issue model requests."
  (nl-llm-cli--eval-state-create
   :dataset-type dataset-type :sampling-config sampling-config
   :model-name model-name :cases (make-hash-table :test 'equal) :correct 0
   :dataset dataset :output-file output-file :processed 0 :total 0 :total-time 0.0))

(defun nl-llm-cli-eval-state-get-case (state index)
  "Return question text, prompt, and expected answer at dataset INDEX.
STATE's dataset is a plist with :get-question, :get-question-text, :get-prompt,
and :get-answer functions."
  (let ((dataset (nl-llm-cli-eval-state-dataset state)))
    (unless dataset (error "Dataset not loaded."))
    (let* ((question (funcall (plist-get dataset :get-question) index))
           (question-text (funcall (plist-get dataset :get-question-text) question))
           (prompt (funcall (plist-get dataset :get-prompt) question))
           (expected (funcall (plist-get dataset :get-answer) question)))
      (list question-text prompt expected))))

(defun nl-llm-cli-eval-state-add-result
    (state task-id prompt expected response answer grader-log correct status
           &optional tokens tps-gen t-gen-ms reasoning-content server-name
           chunk-idx problem-idx)
  "Store one llama-eval result in STATE and recompute its correct count.

The argument order and stored fields follow `EvalState.add_result' in
`examples/llama-eval/llama-eval.py'. Repeated TASK-ID values replace the
previous row, as Python dictionary assignment does."
  (let* ((cases (nl-llm-cli-eval-state-cases state))
         (result (list :task_id task-id :prompt prompt :expected expected
                       :response response :answer answer :grader_log grader-log
                       :correct correct :status status :tokens tokens
                       :tps_gen tps-gen :t_gen_ms t-gen-ms
                       :reasoning_content reasoning-content
                       :server_name server-name :chunk_idx (or chunk-idx 0)
                       :problem_idx (or problem-idx 0))))
    (puthash task-id result cases)
    (let ((count 0))
      (maphash (lambda (_id row)
                 (when (plist-get row :correct) (setq count (1+ count))))
               cases)
      (setf (nl-llm-cli-eval-state-correct state) count))
    result))

(defun nl-llm-cli-eval-state-n-server-errors (state)
  "Return the number of `server_error' cases recorded in STATE."
  (let ((count 0))
    (maphash (lambda (_id row)
               (when (equal (plist-get row :status) "server_error")
                 (setq count (1+ count))))
             (nl-llm-cli-eval-state-cases state))
    count))

(defun nl-llm-cli-eval-state-accuracy-ci (state)
  "Return STATE's Wilson interval over rows whose status is `ok'."
  (let ((correct 0) (total 0))
    (maphash (lambda (_id row)
               (when (equal (plist-get row :status) "ok")
                 (setq total (1+ total))
                 (when (plist-get row :correct)
                   (setq correct (1+ correct)))))
             (nl-llm-cli-eval-state-cases state))
    (nl-llm-cli-wilson-interval correct total)))

(defun nl-llm-cli-eval-state-summary (state)
  "Return llama-eval's existing-results summary for STATE."
  (let ((correct 0) (total 0) (server-errors
                               (nl-llm-cli-eval-state-n-server-errors state)))
    (maphash (lambda (_id row)
               (when (equal (plist-get row :status) "ok")
                 (setq total (1+ total))
                 (when (plist-get row :correct)
                   (setq correct (1+ correct)))))
             (nl-llm-cli-eval-state-cases state))
    (concat
     (make-string 60 ?=) "\n"
     (if (= total 0)
         "Results: 0/0 correct (0.0%)\n"
       (let ((interval (nl-llm-cli-eval-state-accuracy-ci state)))
         (format "Results: %d/%d correct (%.1f%%) [%.1f%%, %.1f%%]\n"
                 correct total (/ (* 100.0 correct) total)
                 (* 100.0 (car interval)) (* 100.0 (cadr interval)))))
     (make-string 60 ?=) "\n"
     (if (> server-errors 0)
         (format "Server errors: %d (not counted in accuracy; run with --resume to retry them)\n"
                 server-errors)
       ""))))

(defun nl-llm-cli-eval-state-display-pair (state task-state)
  "Return the reference progress columns for STATE and TASK-STATE plist."
  (let ((dataset-type (nl-llm-cli-eval-state-dataset-type state)))
    (if (not (member dataset-type '("humaneval" "classeval" "agentic")))
        (list (plist-get task-state :expected)
              (let ((answer (plist-get task-state :answer)))
                (if (and answer (not (equal answer ""))) answer "N/A")))
      (let ((expected dataset-type)
            (reason (or (plist-get (plist-get task-state :grader_log) :reason) "")))
        (condition-case nil
            (let* ((json-object-type 'alist)
                   (json-key-type 'symbol)
                   (decoded (json-read-from-string
                             (or (plist-get task-state :expected) "")))
                   (task-id (alist-get 'task_id decoded)))
              (when task-id (setq expected task-id)))
          (error nil))
        (when (plist-get task-state :correct) (setq reason "ok"))
        (list expected (or (and (> (length reason) 0)
                                (substring reason 0 (min 28 (length reason)))) "N/A"))))))

(defun nl-llm-cli--eval-left-pad (value width)
  "Return VALUE followed by spaces to minimum character WIDTH."
  (concat value (make-string (max 0 (- width (length value))) ? )))

(defun nl-llm-cli-eval-escape-html (value)
  "Escape VALUE with the substitutions used by llama-eval HTML output.
Ampersands are replaced first so newly inserted entities are not re-escaped."
  (let ((text (or value "")))
    (setq text (replace-regexp-in-string "&" "&amp;" text t t))
    (setq text (replace-regexp-in-string "<" "&lt;" text t t))
    (setq text (replace-regexp-in-string ">" "&gt;" text t t))
    (setq text (replace-regexp-in-string "\"" "&quot;" text t t))
    (replace-regexp-in-string "'" "&#39;" text t t)))

(defun nl-llm-cli--eval-json-escape-ascii (text)
  "Return a JSON string for TEXT with Python `json.dumps' ASCII escaping."
  (let ((encoded (json-encode-string text)) (index 0) (out ""))
    (while (< index (length encoded))
      (let ((char (aref encoded index)))
        (if (<= char 127)
            (setq out (concat out (char-to-string char)))
          (setq out
                (concat out
                        (if (<= char #xffff)
                            (format "\\u%04x" char)
                          (let* ((value (- char #x10000))
                                 (high (+ #xd800 (ash value -10)))
                                 (low (+ #xdc00 (logand value #x3ff))))
                            (format "\\u%04x\\u%04x" high low))))))
      (setq index (1+ index))))
    out))

(defun nl-llm-cli--eval-json-pairs (object)
  "Return ordered key/value pairs for JSON OBJECT."
  (cond
   ((hash-table-p object)
    (let (pairs)
      (maphash (lambda (key value) (push (cons key value) pairs)) object)
      (nreverse pairs)))
   ((and (listp object) object (keywordp (car object)))
    (let (pairs)
      (while object
        (push (cons (substring (symbol-name (pop object)) 1) (pop object)) pairs))
      (nreverse pairs)))
   ((and (listp object) (or (null object) (consp (car object)))) object)
   (t nil)))

(defun nl-llm-cli--eval-json-pretty (value &optional depth)
  "Format VALUE like Python `json.dumps(value, indent=2)'."
  (let ((depth (or depth 0)))
    (cond
     ((stringp value) (nl-llm-cli--eval-json-escape-ascii value))
     ((equal value '(:json-empty-object)) "{}")
     ((or (eq value t) (eq value :true)) "true")
     ((or (null value) (eq value :null)) "null")
     ((eq value :false) "false")
     ((numberp value) (format "%s" value))
     ((or (hash-table-p value)
          (and (listp value) value
               (or (keywordp (car value)) (consp (car value)))))
      (let ((pairs (nl-llm-cli--eval-json-pairs value)))
        (if (null pairs) "{}"
          (concat "{\n"
                  (mapconcat
                   (lambda (pair)
                     (let ((key (format "%s" (car pair)))
                           (item (cdr pair)))
                       (concat (make-string (* 2 (1+ depth)) ? )
                               (nl-llm-cli--eval-json-escape-ascii key)
                               ": "
                               (if (and (equal key "correct") (null item)) "false"
                                 (nl-llm-cli--eval-json-pretty item (1+ depth))))))
                   pairs ",\n")
                  "\n" (make-string (* 2 depth) ? ) "}"))))
     ((or (vectorp value) (listp value))
      (let ((items (append value nil)))
        (if (null items) "[]"
          (concat "[\n"
                  (mapconcat (lambda (item)
                               (concat (make-string (* 2 (1+ depth)) ? )
                                       (nl-llm-cli--eval-json-pretty item (1+ depth))))
                             items ",\n")
                  "\n" (make-string (* 2 depth) ? ) "]"))))
     (t "null"))))

(defun nl-llm-cli-eval-state-dump-html (state tasks-to-save all-cases)
  "Render and write the llama-eval HTML report for STATE.
TASKS-TO-SAVE is a list of (INDEX . TASK-ID) pairs and ALL-CASES maps ids to
result plists.  Return the exact document written beside STATE's output file."
  (let* ((completed 0) (n-correct 0) (n-server-errors 0) (rows nil)
         (n-pending 0) (accuracy 0.0) (ci '(0.0 1.0)) (groups nil)
         (sampling (nl-llm-cli-eval-state-sampling-config state))
         (sampling-parts nil) (summary-rows "") (rows-html "") html-content)
    (maphash (lambda (_id row)
               (let ((status (plist-get row :status)))
                 (when (equal status "ok")
                   (setq completed (1+ completed))
                   (when (plist-get row :correct) (setq n-correct (1+ n-correct))))
                 (when (equal status "server_error")
                   (setq n-server-errors (1+ n-server-errors)))))
             all-cases)
    (setq n-pending (- (length tasks-to-save) completed n-server-errors))
    (when (> completed 0)
      (setq accuracy (* 100.0 (/ (float n-correct) completed))
            ci (nl-llm-cli-wilson-interval n-correct completed)))
    (when (and (listp sampling) (keywordp (car sampling)))
      (while sampling
        (let ((key (substring (symbol-name (pop sampling)) 1))
              (value (pop sampling)))
          (unless (null value)
            (push (format "%s=%s" key value) sampling-parts))))
      (setq sampling-parts (nreverse sampling-parts)))
    (let ((sampling-str (if sampling-parts (mapconcat #'identity sampling-parts ", ") "default")))
      (dolist (task tasks-to-save)
        (let* ((task-id (cdr task))
               (case (gethash task-id all-cases))
               (case (or case nil))
               (status (or (plist-get case :status) "pending"))
               (expected (or (plist-get case :expected) ""))
               (answer (if (and (equal status "ok") (plist-get case :answer))
                           (plist-get case :answer) ""))
               (correct (and (equal status "ok") (plist-get case :correct)))
               (response (or (plist-get case :response) ""))
               (prompt (or (plist-get case :prompt) ""))
               (grader (or (plist-get case :grader_log) (make-hash-table :test 'equal)))
               (tokens (plist-get case :tokens))
               (tps (plist-get case :tps_gen))
               (t-gen (plist-get case :t_gen_ms))
               (reasoning (or (plist-get case :reasoning_content) ""))
               (server (or (plist-get case :server_name) ""))
               (status-class (cond ((equal status "ok") (if correct "correct" "incorrect"))
                                   ((equal status "pending") "pending")
                                   ((equal status "server_error") "server-error")
                                   (t "error")))
               (status-text (cond ((equal status "ok") (if correct "✓" "✗"))
                                  ((equal status "pending") "–")
                                  ((equal status "server_error") "⚠") (t "!")))
               (transcript (plist-get grader :transcript))
               (transcript-link
                (if (and (stringp transcript) (string-suffix-p ".json" transcript))
                    (let ((base (substring transcript 0 -5)))
                      (format "<b>Transcript</b> <a href=\"%s.html\">%s.html</a><br>"
                              (nl-llm-cli-eval-escape-html base)
                              (nl-llm-cli-eval-escape-html base)))
                  "")))
          (push
           (format
            (concat "<tr class=\"task-row\" onclick=\"toggleDetails('%s')\">\n"
                    "                <td>%s</td>\n                <td class=\"%s\">%s</td>\n"
                    "                <td>%s</td>\n                <td class=\"%s\">%s</td>\n"
                    "                <td>%s</td>\n                <td>%s</td>\n"
                    "                <td>%s</td>\n                <td>%s</td>\n"
                    "            </tr>\n            <tr id=\"details-%s\" class=\"details-row\">\n"
                    "                <td colspan=\"8\">\n                    <div class=\"details-content\">\n"
                    "                        %s\n                        <b>Prompt</b><pre>%s</pre>\n"
                    "                        <b>Response</b><pre>%s</pre>\n                        %s\n"
                    "                        <b>Grader</b><pre>%s</pre>\n"
                    "                    </div>\n                </td>\n            </tr>")
            task-id task-id status-class status-text
            (nl-llm-cli-eval-escape-html expected)
            (if (equal status "ok") status-class "")
            (nl-llm-cli-eval-escape-html answer)
            (if tokens (format "%s" tokens) "")
            (if tps (format "%.1f" tps) "")
            (if t-gen (format "%.1f" (/ t-gen 1000.0)) "")
            (nl-llm-cli-eval-escape-html server) task-id transcript-link
            (nl-llm-cli-eval-escape-html prompt)
            (nl-llm-cli-eval-escape-html response)
            (if (> (length reasoning) 0)
                (format "<b>Reasoning</b><pre>%s</pre>"
                        (nl-llm-cli-eval-escape-html reasoning)) "")
            (nl-llm-cli-eval-escape-html (nl-llm-cli--eval-json-pretty grader)))
           rows)))
      (setq rows-html (mapconcat #'identity (nreverse rows) "\n"))
      (maphash
       (lambda (task-id case)
         (when (equal (plist-get case :status) "ok")
           (let* ((pidx (or (plist-get case :problem_idx)
                            (let* ((parts (split-string task-id "_"))
                                   (count (length parts)))
                              (if (>= count 3)
                                  (string-to-number (car (last parts))) 0))))
                  (found (assoc pidx groups)))
             (if found (setcdr found (cons case (cdr found)))
               (push (cons pidx (list case)) groups)))))
       all-cases)
      (when groups
        (setq groups (sort groups (lambda (a b) (< (car a) (car b)))))
        (setq summary-rows
              (mapconcat
               (lambda (group)
                 (let* ((cases (cdr group)) (runs (length cases)) (n-ok 0)
                        (tokens nil) (tps nil) (tg nil))
                   (dolist (case cases)
                     (when (plist-get case :correct) (setq n-ok (1+ n-ok)))
                     (when (plist-get case :tokens) (push (plist-get case :tokens) tokens))
                     (when (plist-get case :tps_gen) (push (plist-get case :tps_gen) tps))
                     (when (plist-get case :t_gen_ms)
                       (push (/ (plist-get case :t_gen_ms) 1000.0) tg)))
                   (let ((stat
                          (lambda (values integer-p)
                            (if (null values) '("–" "–" "–")
                              (list (if integer-p (format "%.0f" (apply #'min values))
                                      (format "%.1f" (apply #'min values)))
                                    (if integer-p (format "%.0f" (/ (apply #'+ values) (float (length values))))
                                      (format "%.1f" (/ (apply #'+ values) (float (length values)))))
                                    (if integer-p (format "%.0f" (apply #'max values))
                                      (format "%.1f" (apply #'max values))))))))
                     (let ((tk (funcall stat tokens t)) (tp (funcall stat tps nil))
                           (ts (funcall stat tg nil)))
                       (format
                        (concat "<tr class=\"summary-row\">\n"
                                "                    <td>%03d</td>\n                    <td>%d</td>\n"
                                "                    <td>%d/%d</td>\n                    <td>%s</td><td>%s</td><td>%s</td>\n"
                                "                    <td>%s</td><td>%s</td><td>%s</td>\n"
                                "                    <td>%s</td><td>%s</td><td>%s</td>\n                </tr>")
                        (car group) runs n-ok runs
                        (nth 0 tk) (nth 1 tk) (nth 2 tk)
                        (nth 0 tp) (nth 1 tp) (nth 2 tp)
                        (nth 0 ts) (nth 1 ts) (nth 2 ts))))))
               groups "\n")))
      (setq html-content
            (concat
             "<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"UTF-8\">\n<title>"
             (upcase (nl-llm-cli-eval-state-dataset-type state)) " Eval</title>\n"
             "<style>\n        body { font-family: system-ui, sans-serif; margin: 0; padding: 16px; background: #fff; color: #222; }\n"
             "        .bar { padding: 8px 0; font-size: 13px; color: #555; font-family: 'SF Mono', 'Menlo', 'Consolas', monospace; display: grid; grid-template-columns: auto 1fr auto 1fr; gap: 2px 12px; align-items: baseline; }\n"
             "        .bar .label { color: #888; }\n        .bar .value { color: #222; }\n"
             "        table { width: 100%; border-collapse: collapse; font-size: 13px; font-family: 'SF Mono', 'Menlo', 'Consolas', monospace; }\n"
             "        th { text-align: left; padding: 6px 8px; border-bottom: 2px solid #ccc; font-weight: 600; }\n"
             "        td { padding: 4px 8px; border-bottom: 1px solid #eee; vertical-align: top; }\n"
             "        .task-row { cursor: pointer; }\n        .task-row:hover { background: #f5f5f5; }\n"
             "        .correct { color: #1a7f37; }\n        .incorrect { color: #cf222e; }\n"
             "        .pending { color: #888; }\n        .error { color: #9a6700; }\n"
             "        .server-error { color: #8250df; }\n        .details-row { display: none; }\n"
             "        .details-row.open { display: table-row; }\n        .details-content { padding: 8px 16px; background: #f6f8fa; font-size: 12px; }\n"
             "        .details-content b { color: #555; }\n        .details-content pre { background: #fff; border: 1px solid #e1e4e8; padding: 8px; overflow-x: auto; white-space: pre-wrap; word-wrap: break-word; margin: 4px 0 8px; }\n"
             "        .summary-table { margin-bottom: 16px; font-size: 13px; width: 100%; }\n"
             "        .summary-row { background: #fafbfc; }\n        .summary-row:hover { background: #f5f5f5; }\n"
             "        .summary-table th { text-align: right; font-weight: 600; }\n        .summary-table th:first-child { text-align: left; }\n"
             "        .summary-table th[colspan] { text-align: center; }\n        .summary-table td { text-align: right; }\n        .summary-table td:first-child { text-align: left; }\n"
             "        .tabs { display: flex; border-bottom: 2px solid #ddd; margin: 12px 0 0; }\n"
             "        .tab-btn { padding: 6px 16px; border: none; background: none; font-size: 13px; cursor: pointer; color: #555; border-bottom: 2px solid transparent; margin-bottom: -2px; font-weight: 500; }\n"
             "        .tab-btn:hover { color: #222; }\n        .tab-btn.active { color: #222; border-bottom-color: #222; font-weight: 600; }\n"
             "        .tab-content { display: none; }\n        .tab-content.active { display: block; }\n</style>\n</head>\n<body>\n"
             "    <div class=\"bar\">\n        <div class=\"label\">Dataset</div><div class=\"value\"><b>"
             (upcase (nl-llm-cli-eval-state-dataset-type state)) "</b></div>\n"
             "        <div class=\"label\">Model</div><div class=\"value\"><b>"
             (or (nl-llm-cli-eval-state-model-name state) "N/A") "</b></div>\n"
             (format "        <div class=\"label\">Accuracy</div><div class=\"value\"><b>%.1f%%</b> [%.1f%%, %.1f%%]</div>\n" accuracy (* 100.0 (car ci)) (* 100.0 (cadr ci)))
             (format "        <div class=\"label\">Correct</div><div class=\"value\"><span class=\"correct\">%d</span> / %d</div>\n" n-correct completed)
             (format "        <div class=\"label\">Pending</div><div class=\"value\">%d</div>\n" n-pending)
             (format "        <div class=\"label\">Server errors</div><div class=\"value\"><span class=\"server-error\">%d</span></div>\n" n-server-errors)
             (format "        <div class=\"label\">Time</div><div class=\"value\">%.1fs</div>\n" (or (nl-llm-cli-eval-state-total-time state) 0.0))
             "        <div class=\"label\">Sampling</div><div class=\"value\">" sampling-str "</div>\n    </div>\n"
             "    <div class=\"tabs\">\n        <button class=\"tab-btn active\" data-tab=\"detailed\" onclick=\"switchTab(this)\">Detailed</button>\n"
             "        <button class=\"tab-btn\" data-tab=\"summary\" onclick=\"switchTab(this)\">Summary</button>\n    </div>\n"
             "    <div id=\"tab-detailed\" class=\"tab-content active\">\n        <table>\n            <thead>\n                <tr>\n"
             "                    <th>ID</th>\n                    <th></th>\n                    <th>Gold</th>\n                    <th>Answer</th>\n                    <th>Tokens</th>\n                    <th>T/s</th>\n                    <th>Gen s</th>\n                    <th>Server</th>\n"
             "                </tr>\n            </thead>\n            <tbody>\n                " rows-html "\n            </tbody>\n        </table>\n    </div>\n"
             "    <div id=\"tab-summary\" class=\"tab-content\">\n        <table class=\"summary-table\">\n            <thead>\n                <tr>\n"
             "                    <th>Problem</th>\n                    <th>Runs</th>\n                    <th>Correct</th>\n                    <th colspan=\"3\">Tokens</th>\n                    <th colspan=\"3\">T/s</th>\n                    <th colspan=\"3\">Gen s</th>\n"
             "                </tr>\n                <tr>\n                    <th></th>\n                    <th></th>\n                    <th></th>\n                    <th>min</th><th>avg</th><th>max</th>\n                    <th>min</th><th>avg</th><th>max</th>\n                    <th>min</th><th>avg</th><th>max</th>\n                </tr>\n            </thead>\n            <tbody>\n                " summary-rows "\n            </tbody>\n        </table>\n    </div>\n"
             "    <script>\n        function toggleDetails(id) { document.getElementById('details-'+id).classList.toggle('open'); }\n"
             "        function switchTab(btn) {\n            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));\n"
             "            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));\n            btn.classList.add('active');\n"
             "            document.getElementById('tab-'+btn.dataset.tab).classList.add('active');\n        }\n    </script>\n</body>\n</html>"))
    (when (nl-llm-cli-eval-state-output-file state)
      (let ((path (concat (nl-llm-cli-eval-state-output-file state) ".html")))
        (with-temp-file path (insert html-content))))
    html-content)))

(defun nl-llm-cli-eval-state-progress (state task-state total-tasks &optional n-correct)
  "Return one llama-eval progress row for TASK-STATE in STATE.
TOTAL-TASKS and N-CORRECT match `EvalState.print_progress'."
  (let* ((dataset (nl-llm-cli-eval-state-dataset-type state))
         (processed (nl-llm-cli-eval-state-processed state))
         (task-id (plist-get task-state :task_id))
         (display-pair (nl-llm-cli-eval-state-display-pair state task-state))
         (display-expected (car display-pair))
         (display-answer (cadr display-pair))
         (tokens (plist-get task-state :tokens))
         (tps (plist-get task-state :tps_gen))
         (t-gen (plist-get task-state :t_gen_ms))
         (server (plist-get task-state :server_name))
         (correct (plist-get task-state :correct))
         (status (plist-get task-state :status))
         (question (or (plist-get task-state :question_text) ""))
         (first-line "")
         (n-correct (or n-correct 0)))
    (dolist (line (split-string question "\n"))
      (when (and (equal first-line "") (string-match-p "[^ \t\r\n]" line))
        (setq first-line line)))
    (let* ((short (substring first-line 0 (min 43 (length first-line))))
           (truncated (concat short (if (> (length first-line) 43) "..."
                                      (concat (make-string (- 43 (length short)) ? ) "..."))))
           (symbol (if correct "✓" (if (equal status "server_error") "⚠" "✗")))
           (ratio (if (> processed 0) (/ (float n-correct) processed) 0.0)))
      (format "%3d/%3d  %s %s   %s    %s %s %s %s %s %s  [%3d/%3d, %.3f]  %s\n"
              processed total-tasks (nl-llm-cli--eval-left-pad task-id 20)
              (upcase dataset) (nl-llm-cli--eval-left-pad truncated 40)
              (nl-llm-cli--eval-left-pad display-expected 16)
              (nl-llm-cli--eval-left-pad display-answer 28)
              (nl-llm-cli--eval-left-pad (if tokens (number-to-string tokens) "N/A") 6)
              (nl-llm-cli--eval-left-pad (if tps (format "%.1f" tps) "N/A") 6)
              (nl-llm-cli--eval-left-pad
               (if t-gen (format "%.1f" (/ t-gen 1000.0)) "N/A") 8)
              symbol n-correct processed ratio
              (if (and server (not (equal server ""))) server "N/A")))))

(defun nl-llm-cli-eval-state-complete-p (state)
  "Return whether every task in STATE's `all-tasks' has an ok case."
  (let ((tasks (nl-llm-cli-eval-state-all-tasks state))
        (completed 0))
    (when tasks
      (maphash (lambda (_task-id row)
                 (when (equal (plist-get row :status) "ok")
                   (setq completed (1+ completed))))
               (nl-llm-cli-eval-state-cases state)))
    (and tasks (= completed (length tasks)))))

(defun nl-llm-cli-eval-state-pending-tasks (state)
  "Return STATE's all-tasks whose recorded status is not `ok'."
  (let ((cases (nl-llm-cli-eval-state-cases state)) pending)
    (dolist (task (nl-llm-cli-eval-state-all-tasks state))
      (let ((row (gethash (cdr task) cases)))
        (unless (and row (equal (plist-get row :status) "ok"))
          (push task pending))))
    (nreverse pending)))

(defun nl-llm-cli-eval-state-dump-data (state)
  "Return the JSON-ready state object written by reference `EvalState.dump'.
Pending rows are built through STATE's dataset hook."
  (let* ((tasks (or (nl-llm-cli-eval-state-all-tasks state)
                    (nl-llm-cli-eval-state-tasks state)))
         (saved-cases (make-hash-table :test 'equal))
         (cases (nl-llm-cli-eval-state-cases state))
         (interval (nl-llm-cli-eval-state-accuracy-ci state)))
    (dolist (task tasks)
      (let* ((index (car task))
             (task-id (cdr task))
             (existing (gethash task-id cases)))
        (if existing
            (puthash task-id existing saved-cases)
          (let* ((case-data (nl-llm-cli-eval-state-get-case state index))
                 (parts (split-string task-id "_" nil))
                 (chunk-text (if (>= (length parts) 3)
                                 (nth (- (length parts) 2) parts) "0")))
            (unless (string-match-p "\\`[+-]?[0-9]+\\'" chunk-text)
              (error "Invalid chunk index in task id: %s" task-id))
            (puthash task-id
                     (list :task_id task-id :prompt (nth 1 case-data)
                           :expected (nth 2 case-data)
                           :question_text (car case-data)
                           :response nil :answer nil
                           :grader_log (make-hash-table :test 'equal)
                           :correct nil :status "pending" :tokens nil
                           :tps_gen nil :t_gen_ms nil :reasoning_content nil
                           :server_name nil :chunk_idx (string-to-number chunk-text)
                           :problem_idx index)
                     saved-cases)))))
    (list :id (nl-llm-cli-eval-state-dataset-type state)
          :model_name (nl-llm-cli-eval-state-model-name state)
          :tasks (vconcat (mapcar #'cdr tasks))
          :task_states
          (list :total (nl-llm-cli-eval-state-total state)
                :correct (nl-llm-cli-eval-state-correct state)
                :total_time (nl-llm-cli-eval-state-total-time state)
                :ci_lower (car interval) :ci_upper (cadr interval)
                :cases saved-cases)
          :sampling_config (nl-llm-cli-eval-state-sampling-config state))))

(defun nl-llm-cli-eval-state-dump (state)
  "Write STATE's JSON and HTML state files, then return its data object.
The JSON uses the b13726 `json.dump(..., indent=2)' layout.  HTML output is
written by `nl-llm-cli-eval-state-dump-html'."
  (let* ((path (nl-llm-cli-eval-state-output-file state))
         (data (nl-llm-cli-eval-state-dump-data state))
         (tasks (or (nl-llm-cli-eval-state-all-tasks state)
                    (nl-llm-cli-eval-state-tasks state)))
         (cases (plist-get (plist-get data :task_states) :cases)))
    (unless path (error "Evaluation state has no output file."))
    (let ((coding-system-for-write 'utf-8-unix))
      (with-temp-file path
        (insert (nl-llm-cli--eval-json-pretty data))))
    (nl-llm-cli-eval-state-dump-html state tasks cases)
    data))

(defun nl-llm-cli--eval-json-plist (object)
  "Convert JSON alist OBJECT recursively into a keyword plist."
  (let (result)
    (dolist (pair object)
      (setq result
            (plist-put result
                       (intern (concat ":" (if (symbolp (car pair))
                                                (symbol-name (car pair))
                                              (car pair))))
                       (let ((value (cdr pair)))
                         (cond
                          ((and (memq (car pair) '(grader_log cases)) (null value))
                           (make-hash-table :test 'equal))
                          ((and (listp value) value (consp (car value))
                                (or (symbolp (caar value)) (stringp (caar value))))
                           (nl-llm-cli--eval-json-plist value))
                          (t value))))))
    (or result (make-hash-table :test 'equal))))

(defun nl-llm-cli-eval-state-load (path &optional dataset-loader)
  "Load saved llama-eval state from PATH using optional DATASET-LOADER.
DATASET-LOADER receives the dataset type and returns a dataset plist accepted
by `nl-llm-cli-eval-state-get-case'."
  (let* ((json-object-type 'alist)
         (json-key-type 'symbol)
         (json-array-type 'list)
         (json-false nil)
         (json-null nil)
         (data (nl-llm-cli--json-read-file path))
         (dataset-type (alist-get 'id data))
         (state (nl-llm-cli-eval-state-new
                 dataset-type (nl-llm-cli--eval-json-plist
                               (alist-get 'sampling_config data))
                 (alist-get 'model_name data)
                 (and dataset-loader (funcall dataset-loader dataset-type)) path))
         (tasks (alist-get 'tasks data))
         (task-states (alist-get 'task_states data))
         (saved-cases (or (alist-get 'cases task-states) nil))
         all-tasks cases)
    (dolist (task-id tasks)
      (let* ((parts (split-string task-id "_" nil))
             (index-text (if (>= (length parts) 3) (car (last parts)) "0"))
             (index (if (string-match-p "\\`[+-]?[0-9]+\\'" index-text)
                        (string-to-number index-text)
                      (error "Invalid problem index in task id: %s" task-id))))
        (push (cons index task-id) all-tasks)))
    (setq all-tasks (nreverse all-tasks))
    (dolist (pair saved-cases)
      (puthash (if (symbolp (car pair)) (symbol-name (car pair)) (car pair))
               (nl-llm-cli--eval-json-plist (cdr pair))
               (or cases (setq cases (make-hash-table :test 'equal)))))
    (setf (nl-llm-cli-eval-state-tasks state) (copy-tree all-tasks)
          (nl-llm-cli-eval-state-all-tasks state) (copy-tree all-tasks)
          (nl-llm-cli-eval-state-cases state) (or cases (make-hash-table :test 'equal))
          (nl-llm-cli-eval-state-task-state-data state)
          (nl-llm-cli--eval-json-plist task-states)
          (nl-llm-cli-eval-state-total state) (or (alist-get 'total task-states) 0)
          (nl-llm-cli-eval-state-correct state) (or (alist-get 'correct task-states) 0)
          (nl-llm-cli-eval-state-total-time state) (or (alist-get 'total_time task-states) 0.0))
    (when (= (nl-llm-cli-eval-state-total state) 0)
      (setf (nl-llm-cli-eval-state-total state) (hash-table-count (nl-llm-cli-eval-state-cases state)))
      (let ((correct 0))
        (maphash (lambda (_id row)
                   (when (plist-get row :correct) (setq correct (1+ correct))))
                 (nl-llm-cli-eval-state-cases state))
        (setf (nl-llm-cli-eval-state-correct state) correct)))
    state))

(defun nl-llm-cli-eval-state-all-tasks-report (state)
  "Return the reference `EvalState.print_all_tasks' report for STATE."
  (let* ((tasks (or (nl-llm-cli-eval-state-all-tasks state)
                    (nl-llm-cli-eval-state-tasks state)))
         (cases (nl-llm-cli-eval-state-cases state))
         (prefix (concat "\nTasks:\n"
                         "  Task ID             Dataset  Prompt (first 40 chars)                        Expected    Answer       Tokens  T/s     Gen s  Status\n"))
         output)
    (dolist (task tasks)
      (let* ((index (car task))
             (task-id (cdr task))
             (case (gethash task-id cases))
             (case (or case nil))
             (case-plist (or case nil))
             (case-data (nl-llm-cli-eval-state-get-case state index))
             (question (car case-data))
             (expected (nth 2 case-data))
             (status (or (plist-get case-plist :status) "pending"))
             (answer (if (equal status "ok")
                         (let ((value (plist-get case-plist :answer)))
                           (if (and value (not (equal value ""))) value "N/A"))
                       "N/A"))
             (tokens (plist-get case-plist :tokens))
             (tps (plist-get case-plist :tps_gen))
             (t-gen (plist-get case-plist :t_gen_ms))
             (server (or (plist-get case-plist :server_name) ""))
             (correct (and (equal status "ok") (plist-get case-plist :correct)))
             (symbol (if correct "✓ " (if (equal status "ok") "✗ " "")))
             (newline (string-match "\n" question))
             (first-line (if newline (substring question 0 newline) question))
             (short (substring first-line 0 (min 43 (length first-line))))
             (question-text
              (concat short (if (> (length first-line) 43) "..."
                              (concat (make-string (- 43 (length short)) ? ) "...")))))
        (push
         (format "  %s %s   %s    %s %s %s %s %s %s%s  %s\n"
                 (nl-llm-cli--eval-left-pad task-id 20)
                 (upcase (nl-llm-cli-eval-state-dataset-type state))
                 (nl-llm-cli--eval-left-pad question-text 40)
                 (nl-llm-cli--eval-left-pad expected 10)
                 (nl-llm-cli--eval-left-pad answer 10)
                 (nl-llm-cli--eval-left-pad (if tokens (number-to-string tokens) "N/A") 6)
                 (nl-llm-cli--eval-left-pad (if tps (format "%.1f" tps) "N/A") 6)
                 (nl-llm-cli--eval-left-pad
                  (if t-gen (format "%.1f" (/ t-gen 1000.0)) "N/A") 8)
                 symbol status server)
         output)))
    (concat prefix (apply #'concat (nreverse output)) "\n")))

(defconst nl-llm-cli--eval-decimal-ranges
  '((#x30 . #x39) (#x660 . #x669) (#x6f0 . #x6f9) (#x7c0 . #x7c9)
    (#x966 . #x96f) (#x9e6 . #x9ef) (#xa66 . #xa6f) (#xae6 . #xaef)
    (#xb66 . #xb6f) (#xbe6 . #xbef) (#xc66 . #xc6f) (#xce6 . #xcef)
    (#xd66 . #xd6f) (#xde6 . #xdef) (#xe50 . #xe59) (#xed0 . #xed9)
    (#xf20 . #xf29) (#x1040 . #x1049) (#x1090 . #x1099) (#x17e0 . #x17e9)
    (#x1810 . #x1819) (#x1946 . #x194f) (#x19d0 . #x19d9) (#x1a80 . #x1a89)
    (#x1a90 . #x1a99) (#x1b50 . #x1b59) (#x1bb0 . #x1bb9) (#x1c40 . #x1c49)
    (#x1c50 . #x1c59) (#xa620 . #xa629) (#xa8d0 . #xa8d9) (#xa900 . #xa909)
    (#xa9d0 . #xa9d9) (#xa9f0 . #xa9f9) (#xaa50 . #xaa59) (#xabf0 . #xabf9)
    (#xff10 . #xff19) (#x104a0 . #x104a9) (#x10d30 . #x10d39)
    (#x11066 . #x1106f) (#x110f0 . #x110f9) (#x11136 . #x1113f)
    (#x111d0 . #x111d9) (#x112f0 . #x112f9) (#x11450 . #x11459)
    (#x114d0 . #x114d9) (#x11650 . #x11659) (#x116c0 . #x116c9)
    (#x11730 . #x11739) (#x118e0 . #x118e9) (#x11950 . #x11959)
    (#x11c50 . #x11c59) (#x11d50 . #x11d59) (#x11da0 . #x11da9)
    (#x11f50 . #x11f59) (#x16a60 . #x16a69) (#x16ac0 . #x16ac9)
    (#x16b50 . #x16b59) (#x1d7ce . #x1d7ff) (#x1e140 . #x1e149)
    (#x1e2f0 . #x1e2f9) (#x1e4f0 . #x1e4f9) (#x1e950 . #x1e959)
    (#x1fbf0 . #x1fbf9))
  "Unicode 15.0 Nd ranges used by Python `re`'s `\\d' and `int'.")

(defun nl-llm-cli--eval-decimal-digit-value (character)
  "Return Python-compatible decimal digit value for CHARACTER, or nil."
  (catch 'digit
    (dolist (range nl-llm-cli--eval-decimal-ranges)
      (when (<= (car range) character (cdr range))
        (throw 'digit (if (> (cdr range) (+ (car range) 9))
                          (% (- character (car range)) 10)
                        (- character (car range))))))))

(defun nl-llm-cli-eval-normalize-number (text)
  "Return the integer parsed from the initial Unicode decimal digits in TEXT.
This follows b13726 `normalize_number': it uses the leading `\\d+' match,
ignores a later suffix, and returns nil when TEXT does not start with a digit."
  (unless (stringp text) (signal 'wrong-type-argument (list 'stringp text)))
  (let ((index 0) (value 0) (digit t) (matched nil))
    (while (and digit (< index (length text)))
      (setq digit (nl-llm-cli--eval-decimal-digit-value (aref text index)))
      (when digit
        (setq value (+ (* value 10) digit) matched t index (1+ index))))
    (when (> index 4300)
      (error "Exceeds the limit (4300 digits) for integer string conversion: value has %d digits; use sys.set_int_max_str_digits() to increase the limit"
             index))
    (and matched value)))

(defun nl-llm-cli--eval-python-space-p (character)
  "Return non-nil when CHARACTER is whitespace for Python `str.strip'."
  (or (<= #x9 character #xd) (<= #x1c character #x20)
      (memq character '(#x85 #xa0 #x1680 #x2028 #x2029 #x202f #x205f #x3000))
      (<= #x2000 character #x200a)))

(defun nl-llm-cli-eval-gsm8k-gold (answer)
  "Extract the GSM8K gold string from raw ANSWER as llama-eval does.
Take the text after the final `####', trim Python whitespace, and convert a
leading Unicode decimal number to its normalized decimal spelling."
  (unless (stringp answer) (signal 'wrong-type-argument (list 'stringp answer)))
  (let ((start 0) delimiter)
    (while (string-match "####" answer start)
      (setq delimiter (match-beginning 0)
            start (match-end 0)))
    (let* ((tail (substring answer (if delimiter (+ delimiter 4) 0)))
           (first 0)
           (last (length tail)))
      (while (and delimiter (< first last)
                  (nl-llm-cli--eval-python-space-p (aref tail first)))
        (setq first (1+ first)))
      (while (and delimiter (> last first)
                  (nl-llm-cli--eval-python-space-p (aref tail (1- last))))
        (setq last (1- last)))
      (let* ((gold (substring tail first last))
             (number (nl-llm-cli-eval-normalize-number gold)))
        (if number (number-to-string number) gold)))))

(defun nl-llm-cli--eval-record-field (record name)
  "Return (present . value) for string field NAME in RECORD."
  (let* ((symbol (intern (concat ":" name)))
         (missing (make-symbol "missing"))
         (value missing))
    (cond
     ((hash-table-p record)
      (setq value (gethash name record missing))
      (when (eq value missing)
        (setq value (gethash (intern name) record missing))))
     ((and (listp record) (keywordp (car-safe record)))
      (if (plist-member record symbol)
          (setq value (plist-get record symbol))))
     ((listp record)
      (let ((pair
             (catch 'nl-llm-cli--eval-field-found
               (dolist (entry record)
                 (when (and (consp entry)
                            (or (equal (car entry) name)
                                (eq (car entry) (intern name))))
                   (throw 'nl-llm-cli--eval-field-found entry)))
               nil)))
        (when pair (setq value (cdr pair))))))
    (if (eq value missing) (cons nil nil) (cons t value))))

(defun nl-llm-cli--eval-python-string (value)
  "Format common scalar VALUE as Python `str'."
  (cond ((null value) "None")
        ((eq value t) "True")
        ((eq value :false) "False")
        ((stringp value) value)
        ((numberp value) (format "%s" value))
        (t (format "%s" value))))

(defun nl-llm-cli-eval-math-record-fields (dataset-type record)
  "Return (question-text answer prompt) for a supplied math dataset RECORD.
DATASET-TYPE is one of `aime', `aime2025', `aime2026', or `gsm8k'. This ports
the corresponding llama-eval row access and prompt methods; dataset fetching
is intentionally left to the caller."
  (let* ((problem (nl-llm-cli--eval-record-field record "problem"))
         (question (nl-llm-cli--eval-record-field record "question"))
         (answer-field (nl-llm-cli--eval-record-field record "answer"))
         (gold-field (nl-llm-cli--eval-record-field record "gold"))
         (text-value
          (cond ((equal dataset-type "aime")
                 (if (car problem) (cdr problem) (cdr question)))
                ((equal dataset-type "aime2025") (cdr question))
                ((equal dataset-type "aime2026") (cdr problem))
                ((equal dataset-type "gsm8k")
                 (if (car problem) (cdr problem) (cdr question)))
                (t (error "Unknown math dataset type: %s" dataset-type))))
         (question-text text-value)
         (prompt-text (nl-llm-cli--eval-python-string text-value))
         (answer
          (if (and (equal dataset-type "gsm8k") (car gold-field))
              (cdr gold-field)
            (let ((raw (cdr answer-field)))
              (if (and (not (equal dataset-type "aime2026")) (stringp raw))
                  (let ((normalized (nl-llm-cli-eval-normalize-number raw)))
                    (if normalized (number-to-string normalized) raw))
                (nl-llm-cli--eval-python-string raw)))))
         (prompt
          (if (equal dataset-type "gsm8k")
              (concat prompt-text
                      "\nPlease reason step by step, and put your final numeric answer within \\boxed{} without any extra characters.\n")
            (concat "Solve the following math problem step by step. Put your answer inside \\boxed{}.\n\n"
                    prompt-text
                    "\n\nRemember to put your answer inside \\boxed{}.\n"))))
    (list question-text answer prompt)))

(defun nl-llm-cli-eval-math-dataset (dataset-type records)
  "Build dataset hook DATASET-TYPE over already loaded math RECORDS.
RECORDS can be a list or vector. Question indexing follows Python list
indices, including negative indices."
  (let ((questions (if (and (vectorp records) (not (stringp records)))
                       (append records nil)
                     records)))
    (unless (listp questions) (error "Math records must be a list or vector."))
    (list :get-question
          (lambda (index)
            (unless (integerp index) (signal 'wrong-type-argument (list 'integerp index)))
            (let ((index (if (< index 0) (+ (length questions) index) index)))
              (unless (and (>= index 0) (< index (length questions)))
                (error "list index out of range"))
              (nth index questions)))
          :get-question-text
          (lambda (record) (car (nl-llm-cli-eval-math-record-fields dataset-type record)))
          :get-prompt
          (lambda (record) (nth 2 (nl-llm-cli-eval-math-record-fields dataset-type record)))
          :get-answer
          (lambda (record) (nth 1 (nl-llm-cli-eval-math-record-fields dataset-type record))))))

(cl-defstruct (nl-llm-cli--eval-mt (:constructor nl-llm-cli--eval-mt-create))
  words index)

(defconst nl-llm-cli--eval-mt-mask #xffffffff)

(defun nl-llm-cli--eval-mt-seed (seed)
  "Create Python-compatible MT19937 state for integer SEED."
  (let* ((seed (abs seed))
         (key (if (= seed 0) '(0)
                (let (words)
                  (while (> seed 0)
                    (push (logand seed nl-llm-cli--eval-mt-mask) words)
                    (setq seed (ash seed -32)))
                  (nreverse words))))
         (words (make-vector 624 0))
         (index 1)
         (key-index 0)
         (remaining (max 624 (length key))))
    (aset words 0 19650218)
    (while (< index 624)
      (aset words index
            (logand nl-llm-cli--eval-mt-mask
                    (+ (* 1812433253
                          (logxor (aref words (1- index))
                                  (ash (aref words (1- index)) -30)))
                       index)))
      (setq index (1+ index)))
    (setq index 1)
    (while (> remaining 0)
      (aset words index
            (logand nl-llm-cli--eval-mt-mask
                    (+ (logxor (aref words index)
                               (* (logxor (aref words (1- index))
                                          (ash (aref words (1- index)) -30))
                                  1664525))
                       (nth key-index key) key-index)))
      (setq index (1+ index) key-index (1+ key-index) remaining (1- remaining))
      (when (= index 624) (aset words 0 (aref words 623)) (setq index 1))
      (when (= key-index (length key)) (setq key-index 0)))
    (setq remaining 623)
    (while (> remaining 0)
      (aset words index
            (logand nl-llm-cli--eval-mt-mask
                    (- (logxor (aref words index)
                               (* (logxor (aref words (1- index))
                                          (ash (aref words (1- index)) -30))
                                  1566083941))
                       index)))
      (setq index (1+ index) remaining (1- remaining))
      (when (= index 624) (aset words 0 (aref words 623)) (setq index 1)))
    (aset words 0 #x80000000)
    (nl-llm-cli--eval-mt-create :words words :index 624)))

(defun nl-llm-cli--eval-mt-next (state)
  "Return the next Python-compatible 32-bit MT19937 value from STATE."
  (let* ((words (nl-llm-cli--eval-mt-words state))
         (index (nl-llm-cli--eval-mt-index state)))
    (when (>= index 624)
      (dotimes (i 624)
        (let* ((y (+ (logand (aref words i) #x80000000)
                     (logand (aref words (mod (1+ i) 624)) #x7fffffff)))
               (next (logxor (aref words (mod (+ i 397) 624)) (ash y -1))))
          (when (/= 0 (logand y 1)) (setq next (logxor next #x9908b0df)))
          (aset words i (logand nl-llm-cli--eval-mt-mask next))))
      (setq index 0))
    (let ((value (aref words index)))
      (setf (nl-llm-cli--eval-mt-index state) (1+ index))
      (setq value (logxor value (ash value -11)))
      (setq value (logxor value (logand (ash value 7) #x9d2c5680)))
      (setq value (logxor value (logand (ash value 15) #xefc60000)))
      (logand nl-llm-cli--eval-mt-mask (logxor value (ash value -18))))))

(defun nl-llm-cli--eval-randbelow (state maximum)
  "Return Python `randbelow' in [0, MAXIMUM) using MT STATE."
  (let ((bits 0) (copy maximum) value)
    (while (> copy 0)
      (setq bits (1+ bits) copy (ash copy -1)))
    (while (progn
             (setq value (ash (nl-llm-cli--eval-mt-next state) (- bits 32)))
             (>= value maximum)))
    value))

(defun nl-llm-cli--eval-shuffle (values state)
  "Shuffle VALUES in place using Python's integer-seeded `random' method."
  (let ((index (1- (length values))))
    (while (> index 0)
      (let ((other (nl-llm-cli--eval-randbelow state (1+ index))))
        (let ((value (aref values index)))
          (aset values index (aref values other))
          (aset values other value)))
      (setq index (1- index))))
  values)

(defun nl-llm-cli-eval-state-setup-tasks (state dataset-size &optional n-cases seed)
  "Set up STATE task order for DATASET-SIZE and optional N-CASES/SEED.

This ports the chunking and shuffle loop of `EvalState.setup_tasks'."
  (unless (> dataset-size 0) (error "Dataset size must be positive"))
  (let* ((n-cases (or n-cases dataset-size))
         (seed (or seed 1234))
         (chunks (floor (+ n-cases dataset-size -1) dataset-size))
         (rng (nl-llm-cli--eval-mt-seed seed))
         (chunk-index 0)
         tasks)
    (while (< chunk-index chunks)
      (let* ((chunk-size (min dataset-size (- n-cases (* chunk-index dataset-size))))
             (indices (make-vector dataset-size 0)))
        (dotimes (index dataset-size) (aset indices index index))
        (nl-llm-cli--eval-shuffle indices rng)
        (dotimes (offset chunk-size)
          (let ((index (aref indices offset)))
            (push (cons index
                        (format "%s_%03d_%03d"
                                (nl-llm-cli-eval-state-dataset-type state)
                                chunk-index index))
                  tasks)))
        (setq chunk-index (1+ chunk-index))))
    (setq tasks (nreverse tasks))
    (setf (nl-llm-cli-eval-state-tasks state) tasks
          (nl-llm-cli-eval-state-all-tasks state) (copy-sequence tasks))
    tasks))

(defconst nl-llm-cli--float32-powers-of-two
  (let ((powers (make-vector 277 0.0)))
    (let ((index 0))
      (while (< index 277)
        (aset powers index (expt 2.0 (- index 149)))
        (setq index (1+ index))))
    powers)
  "Binary64 powers used by binary32 rounding, from 2^-149 to 2^127.")

(defun nl-llm-cli--power-of-two (exponent)
  "Return 2^EXPONENT using the cached binary32 rounding range when possible."
  (if (and (<= -149 exponent) (<= exponent 127))
      (aref nl-llm-cli--float32-powers-of-two (+ exponent 149))
    (expt 2.0 exponent)))

(defun nl-llm-cli--float32-round (number)
  "Round finite NUMBER to the nearest IEEE-754 binary32 value."
  (if (= number 0.0) number
    (let* ((magnitude (abs number))
           (exponent (floor (/ (log magnitude) (log 2.0))))
           (power (nl-llm-cli--power-of-two exponent)))
      (while (>= magnitude (* 2.0 power))
        (setq exponent (1+ exponent)
              power (nl-llm-cli--power-of-two exponent)))
      (while (< magnitude power)
        (setq exponent (1- exponent)
              power (nl-llm-cli--power-of-two exponent)))
      (let* ((step (nl-llm-cli--power-of-two
                    (if (< magnitude 1.1754943508222875e-38)
                        -149
                      (- exponent 23))))
             (rounded (* (float (round (/ magnitude step))) step)))
        (if (< number 0) (- rounded) rounded)))))

(defun nl-llm-cli--multiple-choice-error-percent (proportion sample-size)
  "Return b13726's binary32 standard error percentage."
  (let* ((one-minus (nl-llm-cli--float32-round (- 1.0 proportion)))
         (product (nl-llm-cli--float32-round (* proportion one-minus)))
         (variance (nl-llm-cli--float32-round (/ product (1- sample-size))))
         (deviation (nl-llm-cli--float32-round (sqrt variance))))
    (nl-llm-cli--float32-round (* 100.0 deviation))))

(defun nl-llm-cli-multiple-choice-report (task-results)
  "Format cumulative accuracy and final summary for TASK-RESULTS.
Each result plist contains :correct and :scores, matching one scored
`multiple_choice_task' in b13726."
  (let ((done 0) (correct 0) (total-answers 0) progress)
    (dolist (result task-results)
      (setq done (1+ done)
            correct (+ correct (if (plist-get result :correct) 1 0))
            total-answers (+ total-answers (length (plist-get result :scores))))
      (push (format "%d\t%.8f\n" done (* 100.0 (/ (float correct) done)))
            progress))
    (when (= done 0) (error "Multiple-choice report needs task results"))
    (let* ((accuracy
            (nl-llm-cli--float32-round
             (/ (nl-llm-cli--float32-round (* 1.0 correct)) done)))
           (accuracy-error
            (if (= done 1) "nan"
              (format "%.4f"
                      (nl-llm-cli--multiple-choice-error-percent accuracy done))))
           (chance
            (nl-llm-cli--float32-round
             (/ (nl-llm-cli--float32-round (* 1.0 done)) total-answers)))
           (chance-error
            (if (= done 1) "nan"
              (format "%.4f"
                      (nl-llm-cli--multiple-choice-error-percent chance done))))
           (accuracy-text (format "%.4f"
                                  (nl-llm-cli--float32-round (* 100.0 accuracy))))
           (chance-text (format "%.4f"
                                (nl-llm-cli--float32-round (* 100.0 chance)))))
      (list :correct correct :tasks done :total-answers total-answers
            :progress (nreverse progress)
            :final-result (format "Final result: %s +/- %s\n"
                                  accuracy-text accuracy-error)
            :random-chance (format "Random chance: %s +/- %s\n"
                                   chance-text chance-error)))))

(defun nl-llm-cli-hellaswag-report (task-results)
  "Format cumulative HellaSwag accuracy and Wilson intervals.
TASK-RESULTS are task result plists with a boolean :correct field."
  (let ((done 0) (correct 0) lines)
    (dolist (result task-results)
      (setq done (1+ done)
            correct (+ correct (if (plist-get result :correct) 1 0)))
      (let* ((frequency (/ (float correct) done))
             (za 1.95996398454)
             (z (/ (* za za) done))
             (confidence (/ (* z (sqrt (* done
                                         (+ (* 4.0 frequency (- 1.0 frequency)) z))))
                            (+ za za)))
             (lower (/ (- (+ frequency (* z 0.5)) confidence) (+ 1.0 z)))
             (upper (/ (+ (+ frequency (* z 0.5)) confidence) (+ 1.0 z))))
        (push (format "%d\t%.8f%%\t[%.4f%%, %.4f%%]\n"
                      done (* frequency 100.0) (* lower 100.0) (* upper 100.0))
              lines)))
    (list :correct correct :tasks done :lines (nreverse lines))))

(defun nl-llm-cli-winogrande-report (task-results)
  "Format cumulative WinoGrande rows and the 100-task final result.
TASK-RESULTS are `nl-llm-cli-winogrande-score-task' result plists."
  (let ((done 0) (correct 0) lines)
    (dolist (task task-results)
      (let* ((scores (plist-get task :scores))
             (first (nl-llm-cli--float32-round
                     (plist-get (car scores) :selection-score)))
             (second (nl-llm-cli--float32-round
                      (plist-get (cadr scores) :selection-score)))
             (predicted (if (> first second) 1 2))
             (answer (plist-get task :answer)))
        (setq done (1+ done)
              correct (+ correct (if (plist-get task :correct) 1 0)))
        (push (format "%d\t%.4f\t%10.6f  %10.6f  %d  %d\n"
                      done (* 100.0 (/ (float correct) done))
                      first second predicted answer)
              lines)))
    (let ((result (list :correct correct :tasks done :lines (nreverse lines))))
      (when (>= done 100)
        (let* ((accuracy (nl-llm-cli--float32-round
                          (/ (nl-llm-cli--float32-round (* 1.0 correct)) done)))
               (error-percent
                (nl-llm-cli--multiple-choice-error-percent accuracy done)))
          (setq result
                (plist-put result :final-result
                           (format "Final Winogrande score(%d tasks): %.4f +/- %.4f\n"
                                   done
                                   (nl-llm-cli--float32-round (* 100.0 accuracy))
                                   error-percent)))))
      result)))

(defun nl-llm-cli-bench-matrix (dimensions)
  "Expand DIMENSIONS into a Cartesian list of parameter plists.

DIMENSIONS is a plist from parameter keys to value lists or raw integer ranges."
  (let ((rows (list nil)))
    (while dimensions
      (let* ((key (pop dimensions))
             (raw-values (pop dimensions))
             (values (nl-llm-cli--bench-dimension-values key raw-values))
            (next nil))
        (unless values (error "Benchmark dimension %s has no values" key))
        (dolist (row rows)
          (dolist (value values)
            (push (plist-put (copy-sequence row) key value) next)))
        (setq rows (nreverse next))))
    rows))

(defconst nl-llm-cli-bench-instance-order
  '(:model :fit-target :fit-min-ctx :n-gpu-layers :n-cpu-moe :split-mode
    :load-mode :lazy-mode :main-gpu :devices :tensor-split
    :tensor-buft-overrides :no-host :repack :embeddings :no-op-offload
    :n-batch :n-ubatch :type-k :type-v :no-kv-offload :flash-attn
    :n-threads :cpu-mask :cpu-strict :n-depth :poll)
  "Outer axis order in b13726 `get_cmd_params_instances'.")

(defun nl-llm-cli--bench-physical-threads ()
  "Count Linux CPU thread-sibling sets as b13726's default math threads."
  (let ((directory "/sys/devices/system/cpu") siblings)
    (when (file-directory-p directory)
      (dolist (cpu (directory-files directory t "\\`cpu[0-9]+\\'"))
        (let ((path (expand-file-name "topology/thread_siblings" cpu)))
          (when (file-readable-p path)
            (with-temp-buffer
              (insert-file-contents path)
              (push (string-trim (buffer-string)) siblings))))))
    (max 1 (length (delete-dups siblings)))))

(defun nl-llm-cli-bench-default-dimensions (&optional default-threads)
  "Return b13726's llama-bench dimension defaults.

DEFAULT-THREADS overrides the source's physical-core math-thread default."
  (list :model '("models/7B/ggml-model-q4_0.gguf")
        :fit-target '(0) :fit-min-ctx '(0) :n-gpu-layers '(-1)
        :n-cpu-moe '(0) :split-mode '("layer") :load-mode '("auto")
        :lazy-mode '("auto") :main-gpu '(0) :devices '(nil)
        :tensor-split '((0.0)) :tensor-buft-overrides '("none")
        :no-host '(nil) :repack '(t) :embeddings '(nil)
        :no-op-offload '(nil) :n-batch '(2048) :n-ubatch '(512)
        :type-k '("f16") :type-v '("f16") :no-kv-offload '(nil)
        :flash-attn '("auto") :n-threads (list (or default-threads
                                                       (nl-llm-cli--bench-physical-threads)))
        :cpu-mask '("0x0") :cpu-strict '(nil) :n-depth '(0) :poll '(50)
        :n-prompt '(512) :n-gen '(128) :n-pg nil))

(defun nl-llm-cli--bench-merge-defaults (dimensions)
  "Return DIMENSIONS with b13726 values supplied for absent or empty axes."
  (let* ((defaults (nl-llm-cli-bench-default-dimensions
                    (plist-get dimensions :default-n-threads)))
         (result nil))
    (dolist (key nl-llm-cli-bench-instance-order)
      (let ((value (and (plist-member dimensions key)
                        (plist-get dimensions key))))
        (setq result (append result
                             (list key (or value (plist-get defaults key)))))))
    (dolist (key '(:n-prompt :n-gen :n-pg))
      (let ((value (and (plist-member dimensions key)
                        (plist-get dimensions key))))
        (setq result (append result
                             (list key (or value (plist-get defaults key)))))))
    result))

(defun nl-llm-cli-bench-instances (dimensions)
  "Expand resolved llama-bench DIMENSIONS into reference test instances.

DIMENSIONS is a plist of all parameter axes in
`nl-llm-cli-bench-instance-order', plus :n-prompt, :n-gen, and :n-pg lists.
The result preserves the nested-loop order and removes zero-sized workloads."
  (setq dimensions (nl-llm-cli--bench-merge-defaults dimensions))
  (let (outer prompts generations pairs result)
    (dolist (key nl-llm-cli-bench-instance-order)
      (unless (plist-member dimensions key)
        (error "Missing llama-bench dimension %s" key))
      (setq outer
            (append outer
                    (list key (nl-llm-cli--bench-dimension-values
                               key (plist-get dimensions key))))))
    (unless (and (plist-member dimensions :n-prompt)
                 (plist-member dimensions :n-gen)
                 (plist-member dimensions :n-pg))
      (error "Missing llama-bench prompt/generation dimensions"))
    (setq prompts (nl-llm-cli--bench-dimension-values
                   :n-prompt (plist-get dimensions :n-prompt))
          generations (nl-llm-cli--bench-dimension-values
                       :n-gen (plist-get dimensions :n-gen))
          pairs (plist-get dimensions :n-pg))
    (dolist (base (nl-llm-cli-bench-matrix outer))
      (dolist (prompt prompts)
        (unless (= prompt 0)
          (push (append base (list :n-prompt prompt :n-gen 0)) result)))
      (dolist (generation generations)
        (unless (= generation 0)
          (push (append base (list :n-prompt 0 :n-gen generation)) result)))
      (dolist (pair pairs)
        (unless (and (= (car pair) 0) (= (cadr pair) 0))
          (push (append base (list :n-prompt (car pair) :n-gen (cadr pair)))
                result))))
    (nreverse result)))

(defconst nl-llm-cli-bench-integer-range-keys
  '(:threads :n-threads :n-prompt :n-gen :n-depth :n-batch :batch-size
    :n-ubatch :ubatch-size :cpu-strict :poll :n-gpu-layers :n-cpu-moe
    :main-gpu :no-kv-offload :embeddings :no-op-offload :no-host :repack
    :fit-target :fit-min-ctx)
  "Benchmark dimensions parsed with b13726 `parse_int_range'.")

(defun nl-llm-cli--bench-dimension-values (key values)
  "Expand raw benchmark dimension VALUES for parameter KEY."
  (if (not (memq key nl-llm-cli-bench-integer-range-keys))
      values
    (let ((allow-negative (eq key :n-gpu-layers)))
      (cond ((stringp values)
             (nl-llm-cli-bench-parse-int-range values allow-negative))
            ((listp values)
             (apply #'append
                    (mapcar (lambda (value)
                              (if (stringp value)
                                  (nl-llm-cli-bench-parse-int-range
                                   value allow-negative)
                                (list value))) values)))
            (t (list values))))))

(defun nl-llm-cli-bench-parse-int-range (text &optional allow-negative)
  "Parse llama-bench integer dimension TEXT into a list of integers.

TEXT supports comma-separated integers and ranges of the form FIRST-LAST,
FIRST-LAST+STEP, or FIRST-LAST*MULTIPLIER. ALLOW-NEGATIVE permits negative
FIRST values, matching `parse_int_range' in b13726."
  (let ((position 0) result
        (number-regexp (if allow-negative "-?[0-9]+" "[0-9]+"))
        (maximum 2147483647)
        (minimum -2147483648))
    (unless (stringp text) (error "invalid range format"))
    (while (< position (length text))
      (let* ((remaining (substring text position))
             (regexp (concat "\\`\\(" number-regexp "\\)"
                             "\\(?:-\\([0-9]+\\)"
                             "\\(?:\\([+*|]\\)\\([0-9]+\\)\\)?\\)?"
                             "\\(?:,\\|\\'\\)")))
        (unless (string-match regexp remaining)
          (error "invalid range format"))
        (let* ((first (string-to-number (match-string 1 remaining)))
               (last-text (match-string 2 remaining))
               (last (if last-text (string-to-number last-text) first))
               (operator (or (match-string 3 remaining) "+"))
               (step (if (match-string 4 remaining)
                         (string-to-number (match-string 4 remaining)) 1))
               (matched (match-end 0))
               (current first))
          (unless (and (<= minimum first maximum)
                       (or (not last-text) (<= 0 last maximum))
                       (<= 0 step maximum))
            (error "stoi"))
          (while (<= current last)
            (push current result)
            (let ((previous current))
              (setq current (cond ((equal operator "+") (+ current step))
                                  ((equal operator "*") (* current step))
                                  (t (error "invalid range format"))))
              (when (<= current previous) (error "invalid range"))))
          (setq position (+ position matched)))))
    (nreverse result)))

(defun nl-llm-cli-bench-summarize (samples-ns token-count)
  "Return llama-bench statistics for SAMPLES-NS and TOKEN-COUNT.

This follows `avg', `stdev', and `test::get_ts' in llama-bench.cpp: the
nanosecond statistics use integer arithmetic and truncate, while throughput
is computed per sample as 1e9 * TOKEN-COUNT / elapsed nanoseconds."
  (let* ((count (length samples-ns))
         (sum (logand (apply #'+ samples-ns) #xffffffffffffffff))
         (average (if (> count 0) (/ sum count) 0))
         (squares (logand
                   (apply #'+ (mapcar (lambda (value) (* value value))
                                      samples-ns)) #xffffffffffffffff))
         (deviation
          (if (<= count 1) 0
            (let* ((denominator (1- count))
                   (first (/ squares denominator))
                   (second (/ (logand (* average average count)
                                      #xffffffffffffffff) denominator))
                   (variance (logand (- first second) #xffffffffffffffff)))
              (floor (sqrt variance)))))
         (rates (mapcar (lambda (elapsed)
                          (/ (* 1000000000.0 token-count) elapsed))
                        samples-ns))
         (mean-rate (if rates (/ (apply #'+ rates) count) 0.0))
         (rate-deviation
          (if (<= count 1) 0.0
            (sqrt (/ (apply #'+
                            (mapcar (lambda (rate)
                                      (let ((delta (- rate mean-rate)))
                                        (* delta delta))) rates))
                     (1- count)))))
         (mean-ns (if (> count 0) average 0)))
    (list :avg-ns mean-ns :stddev-ns deviation
          :samples-ts rates :avg-ts mean-rate :stddev-ts rate-deviation)))

(defun nl-llm-cli--batched-bench-int-values (values)
  "Return integer VALUES from a list or comma-separated benchmark string."
  (if (stringp values)
      (mapcar (lambda (part)
                (unless (string-match-p "\\`[ \t]*[-+]?[0-9]+[ \t]*\\'" part)
                  (error "invalid value: %S" part))
                (string-to-number part))
              (split-string values "," nil))
    values))

(defun nl-llm-cli-batched-bench-plan (parameters)
  "Return b13726 batched-bench workload rows from PARAMETERS.

PARAMETERS is a plist with :n-pp, :n-tg, and :n-pl lists, :n-kv-max,
:is-pp-shared, and optionally :kv-unified. Rows preserve the nested-loop
order in batched-bench.cpp and omit workloads exceeding the context limit."
  (let ((prompts (nl-llm-cli--batched-bench-int-values
                  (plist-get parameters :n-pp)))
        (generations (nl-llm-cli--batched-bench-int-values
                      (plist-get parameters :n-tg)))
        (parallelism (nl-llm-cli--batched-bench-int-values
                      (plist-get parameters :n-pl)))
        (maximum (plist-get parameters :n-kv-max))
        (shared (plist-get parameters :is-pp-shared))
        (unified (plist-get parameters :kv-unified))
        rows)
    (dolist (prompt prompts)
      (dolist (generation generations)
        (dolist (parallel parallelism)
          (let ((n-kv (+ (if shared
                             (if unified prompt (* parallel prompt))
                           (* parallel prompt))
                         (* parallel generation))))
            (when (<= n-kv maximum)
              (push (list :pp prompt :tg generation :pl parallel :n-kv n-kv)
                    rows))))))
    (nreverse rows)))

(defun nl-llm-cli-batched-bench-format-row (parameters row t-pp-us t-tg-us
                                                       format)
  "Format one b13726 batched-bench ROW for md or jsonl output.

PARAMETERS supplies context, batch, attention, sharing, GPU, and thread
settings. T-PP-US and T-TG-US are measured microseconds."
  (let* ((prompt (plist-get row :pp))
         (generation (plist-get row :tg))
         (parallel (plist-get row :pl))
         (shared (plist-get parameters :is-pp-shared))
         (prompt-time (nl-llm-cli--float32-round (/ t-pp-us 1000000.0)))
         (generation-time (nl-llm-cli--float32-round (/ t-tg-us 1000000.0)))
         (total-time (nl-llm-cli--float32-round (+ prompt-time generation-time)))
         (prompt-speed (nl-llm-cli--float32-round
                        (/ (if shared prompt (* parallel prompt)) prompt-time)))
         (generation-speed (nl-llm-cli--float32-round
                            (/ (* parallel generation) generation-time)))
         (total-speed (nl-llm-cli--float32-round
                       (/ (+ (if shared prompt (* parallel prompt))
                             (* parallel generation)) total-time))))
    (pcase format
      ('md (format "|%6d | %6d | %4d | %6d | %8.3f | %8.2f | %8.3f | %8.2f | %8.3f | %8.2f |\n"
                   prompt generation parallel (plist-get row :n-kv)
                   prompt-time prompt-speed generation-time generation-speed
                   total-time total-speed))
      ('jsonl
       (format
        "{\"n_kv_max\": %d, \"n_batch\": %d, \"n_ubatch\": %d, \"flash_attn\": %d, \"is_pp_shared\": %d, \"n_gpu_layers\": %d, \"n_threads\": %d, \"n_threads_batch\": %d, \"pp\": %d, \"tg\": %d, \"pl\": %d, \"n_kv\": %d, \"t_pp\": %f, \"speed_pp\": %f, \"t_tg\": %f, \"speed_tg\": %f, \"t\": %f, \"speed\": %f}\n"
        (plist-get parameters :n-kv-max) (plist-get parameters :n-batch)
        (plist-get parameters :n-ubatch) (plist-get parameters :flash-attn)
        (if shared 1 0) (plist-get parameters :n-gpu-layers)
        (plist-get parameters :n-threads) (plist-get parameters :n-threads-batch)
        prompt generation parallel (plist-get row :n-kv)
        prompt-time prompt-speed generation-time generation-speed
        total-time total-speed))
      (_ (error "Unsupported batched benchmark format: %S" format)))))

(defun nl-llm-cli-batched-bench-md-header ()
  "Return the b13726 batched-bench Markdown header and separator."
  (format
   (concat "|%6s | %6s | %4s | %6s | %8s | %8s | %8s | %8s | %8s | %8s |\n"
           "|%6s-|-%6s-|-%4s-|-%6s-|-%8s-|-%8s-|-%8s-|-%8s-|-%8s-|-%8s-|\n")
   "PP" "TG" "B" "N_KV" "T_PP s" "S_PP t/s" "T_TG s" "S_TG t/s" "T s" "S t/s"
   "------" "------" "----" "------" "--------" "--------" "--------"
   "--------" "--------" "--------"))

(defun nl-llm-cli-batched-bench-run (backend parameters &optional format)
  "Run a batched benchmark through BACKEND and return formatted output.

BACKEND must provide :generate-batch, called with PARAMETERS and each
workload row. It returns a plist with :t-pp-us and :t-tg-us timings in
microseconds. FORMAT is `md' (the default) or `jsonl'."
  (let ((generate-batch (plist-get backend :generate-batch))
        (format (or format 'md))
        (rows (nl-llm-cli-batched-bench-plan parameters)))
    (unless (functionp generate-batch)
      (error "Backend lacks :generate-batch hook for batched-bench"))
    (unless (memq format '(md jsonl))
      (error "Unsupported batched benchmark format: %S" format))
    (concat
     (if (eq format 'md) (nl-llm-cli-batched-bench-md-header) "")
     (mapconcat
      (lambda (row)
        (let ((timings (funcall generate-batch parameters row)))
          (nl-llm-cli-batched-bench-format-row
           parameters row (plist-get timings :t-pp-us)
           (plist-get timings :t-tg-us) format)))
      rows ""))))

(defvar nl-llm-cli-bench-csv-reference-fields)

(defun nl-llm-cli--bench-keys (row)
  "Return regular benchmark fields in reference order for full ROWs.
For partial ROWs, preserve plist order; always exclude sample arrays."
  (if (cl-every
       (lambda (field)
         (plist-member
          row (intern (concat ":" (replace-regexp-in-string "_" "-" field)))))
       nl-llm-cli-bench-csv-reference-fields)
      (mapcar (lambda (field)
                (intern (concat ":" (replace-regexp-in-string "_" "-" field))))
              nl-llm-cli-bench-csv-reference-fields)
    (let ((rest row) keys)
      (while rest
        (let ((key (pop rest)))
          (unless (memq key '(:samples-ns :samples-ts))
            (push key keys)))
        (pop rest))
      (nreverse keys))))

(defun nl-llm-cli--json-quote (text)
  "Return TEXT as a JSON string literal."
  (let ((index 0) (length (length text)) pieces)
    (while (< index length)
      (let ((char (aref text index)))
        (push (cond ((= char ?\") "\\\"")
                    ((= char ?\\) "\\\\")
                    ((< char 32) (format "\\u%04x" char))
                    (t (char-to-string char))) pieces))
      (setq index (1+ index)))
    (concat "\"" (apply #'concat (nreverse pieces)) "\"")))

(defun nl-llm-cli--json-value (value)
  "Return VALUE as a JSON scalar."
  (cond ((stringp value) (nl-llm-cli--json-quote value))
        ((numberp value) (number-to-string value))
        ((eq value t) "true")
        ((null value) "null")
        (t (nl-llm-cli--json-quote (format "%s" value)))))

(defconst nl-llm-cli-bench-csv-reference-fields
  '("build_commit" "build_number" "cpu_info" "gpu_info" "backends"
    "model_filename" "model_type" "model_size" "model_n_params"
    "n_batch" "n_ubatch" "n_threads" "cpu_mask" "cpu_strict" "poll"
    "type_k" "type_v" "n_gpu_layers" "n_cpu_moe" "split_mode"
    "main_gpu" "no_kv_offload" "flash_attn" "devices" "tensor_split"
    "tensor_buft_overrides" "load_mode" "lazy_mode" "embeddings"
    "no_op_offload" "no_host" "repack" "fit_target" "fit_min_ctx"
    "n_prompt" "n_gen" "n_depth" "test_time" "avg_ns" "stddev_ns"
    "avg_ts" "stddev_ts")
  "Field order printed by b13726 `llama-bench --output csv`.")

(defconst nl-llm-cli-bench-json-integer-fields
  '("build_number" "n_batch" "n_ubatch" "n_threads" "poll" "model_size"
    "model_n_params" "n_gpu_layers" "main_gpu" "n_prompt" "n_gen"
    "n_depth" "avg_ns" "stddev_ns" "no_op_offload" "n_cpu_moe"
    "fit_target" "fit_min_ctx" "flash_attn")
  "Fields classified as integers by b13726 `llama-bench` JSON output.")

(defconst nl-llm-cli-bench-json-boolean-fields
  '("f16_kv" "no_kv_offload" "cpu_strict" "embeddings" "no_host" "repack")
  "Fields classified as booleans by b13726 `llama-bench` JSON output.")

(defconst nl-llm-cli-bench-json-float-fields '("avg_ts" "stddev_ts")
  "Fields classified as floats by b13726 `llama-bench` JSON output.")

(defun nl-llm-cli--bench-json-field-value (field value)
  "Render benchmark FIELD's VALUE using b13726 field typing."
  (cond ((member field nl-llm-cli-bench-json-boolean-fields)
         (if (or (eq value t) (and (numberp value) (/= value 0))
                 (and (stringp value) (not (equal value "0"))))
             "true" "false"))
        ((member field nl-llm-cli-bench-json-integer-fields)
         (if (numberp value) (number-to-string value) (format "%s" value)))
        ((member field nl-llm-cli-bench-json-float-fields)
         (if (numberp value) (format "%.6f" value) (format "%s" value)))
        (t (nl-llm-cli--json-quote (format "%s" (or value ""))))))

(defun nl-llm-cli--bench-text-value (field value)
  "Render FIELD VALUE as a b13726 CSV or SQL data string."
  (cond ((member field nl-llm-cli-bench-json-float-fields)
         (if (numberp value) (format "%.6f" value) (format "%s" value)))
        ((member field nl-llm-cli-bench-json-boolean-fields)
         (if (or (eq value t) (and (numberp value) (/= value 0))
                 (and (stringp value) (not (equal value "0")))) "1" "0"))
        (t (format "%s" (or value "")))))

(defun nl-llm-cli-bench-csv-header (&optional fields)
  "Return a b13726 CSV header line for FIELDS.
FIELDS defaults to `nl-llm-cli-bench-csv-reference-fields'."
  (concat (mapconcat #'identity
                     (or fields nl-llm-cli-bench-csv-reference-fields) ",")
          "\n"))

(defun nl-llm-cli--bench-sql-field-type (field)
  "Return b13726 SQL column type for FIELD."
  (cond ((or (member field nl-llm-cli-bench-json-integer-fields)
             (member field nl-llm-cli-bench-json-boolean-fields)) "INTEGER")
        ((member field nl-llm-cli-bench-json-float-fields) "REAL")
        (t "TEXT")))

(defun nl-llm-cli-bench-sql-header (&optional fields)
  "Return a b13726 SQL schema for FIELDS.
FIELDS defaults to `nl-llm-cli-bench-csv-reference-fields'."
  (let ((columns (or fields nl-llm-cli-bench-csv-reference-fields)))
    (concat "CREATE TABLE IF NOT EXISTS llama_bench (\n"
            (mapconcat
             (lambda (field)
               (format "  %s %s" field (nl-llm-cli--bench-sql-field-type field)))
             columns ",\n")
            "\n);\n\n")))

(defun nl-llm-cli--bench-md-width (field)
  "Return b13726 markdown width and alignment for FIELD."
  (or (cdr (assoc field
                  '(("model" . -30) ("t/s" . 20) ("size" . 10)
                    ("params" . 10) ("n_gpu_layers" . 3)
                    ("n_threads" . 7) ("n_batch" . 7) ("n_ubatch" . 8)
                    ("type_k" . 6) ("type_v" . 6) ("split_mode" . 6)
                    ("load_mode" . 10) ("flash_attn" . 3)
                    ("devices" . -12) ("test" . 15)
                    ("no_op_offload" . 4) ("no_host" . 4) ("repack" . 3))))
      (let ((size (max (length field) 10)))
        (if (nl-llm-cli--bench-string-field-p field) (- size) size))))

(defun nl-llm-cli--bench-md-option-active-p (options key default)
  "Return non-nil when OPTIONS varies KEY from DEFAULT as llama-bench does."
  (when (plist-member options key)
    (let* ((value (plist-get options key))
           (values (if (and (listp value) (not (stringp value)))
                       value (list value))))
      (or (> (length values) 1) (not (equal values default))))))

(defun nl-llm-cli--bench-default-threads ()
  "Return the CPU math thread default used by b13726 on this host."
  (let ((count 0))
    (when (file-readable-p "/proc/cpuinfo")
      (with-temp-buffer
        (insert-file-contents "/proc/cpuinfo")
        (goto-char (point-min))
        (while (re-search-forward "^processor[ \t]*:" nil t)
          (setq count (1+ count)))))
    (if (> count 0) count (or (num-processors) 1))))

(defun nl-llm-cli-bench-md-fields (options backend)
  "Return b13726 markdown columns for benchmark OPTIONS and BACKEND.

OPTIONS is a plist of test parameter values. Values that vary across a
benchmark dimension are lists; numeric and boolean values use the source
parameter representation. Set :DEFAULT-N-THREADS when the source's dynamic
default differs from this host's usual value. BACKEND is the source backend
name."
  (let* ((cpu (or (string-match-p "CPU" backend)
                  (string-match-p "BLAS" backend)
                  (string-match-p "ZenDNN" backend)))
         (fields (list "model" "size" "params" "backend"))
         (conditional
          '((:n-cpu-moe "n_cpu_moe" (0))
            (:n-threads "n_threads" (5))
            (:cpu-mask "cpu_mask" ("0x0"))
            (:cpu-strict "cpu_strict" (0))
            (:poll "poll" (50))
            (:n-batch "n_batch" (2048))
            (:n-ubatch "n_ubatch" (512))
            (:type-k "type_k" ("f16"))
            (:type-v "type_v" ("f16"))
            (:main-gpu "main_gpu" (0))
            (:split-mode "split_mode" ("layer"))
            (:no-kv-offload "no_kv_offload" (0))
            (:flash-attn "flash_attn" ("auto"))
            (:devices "devices" ())
            (:tensor-split "tensor_split" ())
            (:tensor-buft-overrides "tensor_buft_overrides" ())
            (:load-mode "load_mode" ("auto"))
            (:lazy-mode "lazy_mode" ("auto"))
            (:embeddings "embeddings" (0))
            (:no-op-offload "no_op_offload" (0))
            (:no-host "no_host" (0))
            (:repack "repack" (1))
            (:fit-target "fit_target" (0))
            (:fit-min-ctx "fit_min_ctx" (0)))))
    (unless cpu (setq fields (append fields '("n_gpu_layers"))))
    (dolist (entry conditional)
      (let ((default (if (eq (car entry) :n-threads)
                         (list (or (plist-get options :default-n-threads)
                                   (nl-llm-cli--bench-default-threads)))
                       (nth 2 entry))))
        (when (if (eq (car entry) :n-threads)
                  (or cpu (nl-llm-cli--bench-md-option-active-p
                           options (car entry) default))
                (nl-llm-cli--bench-md-option-active-p
                 options (car entry) default))
          (setq fields (append fields (list (nth 1 entry)))))))
    (append fields '("test" "t/s"))))

(defun nl-llm-cli--bench-string-field-p (field)
  "Return non-nil when b13726 classifies FIELD as a string."
  (not (or (member field nl-llm-cli-bench-json-integer-fields)
           (member field nl-llm-cli-bench-json-boolean-fields)
           (member field nl-llm-cli-bench-json-float-fields))))

(defun nl-llm-cli--bench-md-display-name (field)
  "Return b13726's abbreviated markdown display name for FIELD."
  (or (cdr (assoc field
                  '(("n_gpu_layers" . "ngl") ("split_mode" . "sm")
                    ("n_threads" . "threads") ("no_kv_offload" . "nkvo")
                    ("flash_attn" . "fa") ("load_mode" . "lm")
                    ("embeddings" . "embd") ("no_op_offload" . "nopo")
                    ("no_host" . "noh") ("repack" . "rpk")
                    ("devices" . "dev") ("tensor_split" . "ts")
                    ("tensor_buft_overrides" . "ot")
                    ("fit_target" . "fitt") ("fit_min_ctx" . "fitc"))))
      field))

(defun nl-llm-cli--bench-md-pad (value width)
  "Pad VALUE to WIDTH using b13726's signed alignment convention."
  (let ((padding (make-string (max 0 (- (abs width) (length value))) ?\s)))
    (if (< width 0) (concat value padding) (concat padding value))))

(defun nl-llm-cli--bench-md-value (row field key)
  "Return b13726's markdown display value for ROW FIELD and KEY."
  (let ((size (plist-get row :model-size))
        (parameters (plist-get row :model-n-params))
        (prompt (or (plist-get row :n-prompt) 0))
        (generated (or (plist-get row :n-gen) 0))
        (depth (or (plist-get row :n-depth) 0)))
    (cond
     ((equal field "model") (or (plist-get row :model-type)
                                  (plist-get row key) ""))
     ((equal field "size")
      (if size
          (if (< size 1073741824)
              (format "%.2f MiB" (/ (float size) 1048576.0))
            (format "%.2f GiB" (/ (float size) 1073741824.0)))
        ""))
     ((equal field "params")
      (if parameters
          (if (< parameters 1000000000)
              (format "%.2f M" (/ (float parameters) 1000000.0))
            (format "%.2f B" (/ (float parameters) 1000000000.0)))
        ""))
     ((equal field "test")
      (concat (cond ((and (> prompt 0) (= generated 0)) (format "pp%d" prompt))
                    ((and (> generated 0) (= prompt 0)) (format "tg%d" generated))
                    (t (format "pp%d+tg%d" prompt generated)))
              (if (> depth 0) (format " @ d%d" depth) "")))
     ((equal field "t/s")
      (format "%.2f ± %.2f" (or (plist-get row :avg-ts) 0.0)
              (or (plist-get row :stddev-ts) 0.0)))
     ((equal field "backend") (or (plist-get row :backend) ""))
     (t (format "%s" (or (plist-get row key) ""))))))

(defun nl-llm-cli--bench-md-header (fields)
  "Render markdown header and separator rows for FIELDS."
  (concat
   (concat "|"
           (mapconcat
            (lambda (field)
              (let ((width (nl-llm-cli--bench-md-width field)))
                (concat " "
                        (nl-llm-cli--bench-md-pad
                         (nl-llm-cli--bench-md-display-name field)
                         width) " |"))) fields "")
           "\n")
   (concat "|"
           (mapconcat
            (lambda (field)
              (let ((width (nl-llm-cli--bench-md-width field)))
                (format " %s%s |"
                        (make-string (1- (abs width)) ?-)
                        (if (> width 0) ":" "-")))) fields "")
           "\n")))

(defun nl-llm-cli-bench-md-header (&optional fields)
  "Return the b13726 default markdown header, or one for FIELDS."
  (nl-llm-cli--bench-md-header
   (or fields '("model" "size" "params" "backend" "n_threads" "test" "t/s"))))

(defun nl-llm-cli--bench-md-row (row keys)
  "Render ROW with b13726 markdown widths for KEYS."
  (concat "|"
          (mapconcat
           (lambda (key)
             (let* ((field (nl-llm-cli--bench-field-name key))
                    (width (nl-llm-cli--bench-md-width field))
                    (value (nl-llm-cli--bench-md-value row field key)))
               (concat " " (nl-llm-cli--bench-md-pad value width) " |")))
           keys "")
          "\n"))

(defun nl-llm-cli--bench-md-footer (row)
  "Render b13726's markdown build footer from ROW when metadata is present."
  (when (or (plist-member row :build-commit) (plist-member row :build-number))
    (format "\nbuild: %s (%s)\n"
            (or (plist-get row :build-commit) "unknown")
            (or (plist-get row :build-number) 0))))

(defun nl-llm-cli--bench-json-array (values)
  "Render VALUES as a b13726 benchmark JSON array."
  (concat "[ "
          (mapconcat (lambda (value)
                       (if (floatp value) (format "%g" value)
                         (nl-llm-cli--json-value value)))
                     values ", ")
          " ]"))

(defun nl-llm-cli--bench-field-name (key)
  "Convert keyword KEY to the benchmark's underscore field spelling."
  (replace-regexp-in-string "-" "_" (substring (symbol-name key) 1)))

(defun nl-llm-cli--bench-json-object (row keys)
  "Render ROW and its sample arrays in b13726 pretty JSON form."
  (concat "  {\n"
          (mapconcat
           (lambda (key)
             (format "    %s: %s,\n"
                     (nl-llm-cli--json-quote (nl-llm-cli--bench-field-name key))
                     (nl-llm-cli--bench-json-field-value
                      (nl-llm-cli--bench-field-name key) (plist-get row key))))
           keys "")
          "    \"samples_ns\": "
          (nl-llm-cli--bench-json-array (plist-get row :samples-ns)) ",\n"
          "    \"samples_ts\": "
          (nl-llm-cli--bench-json-array (plist-get row :samples-ts)) "\n"
          "  }"))

(defun nl-llm-cli--bench-jsonl-object (row keys)
  "Render ROW and its sample arrays as one b13726 JSONL row."
  (concat "{"
          (mapconcat
           (lambda (key)
             (concat (nl-llm-cli--json-quote (nl-llm-cli--bench-field-name key))
                     ": " (nl-llm-cli--bench-json-field-value
                           (nl-llm-cli--bench-field-name key) (plist-get row key))
                     ", "))
           keys "")
          "\"samples_ns\": "
          (nl-llm-cli--bench-json-array (plist-get row :samples-ns)) ", "
          "\"samples_ts\": "
          (nl-llm-cli--bench-json-array (plist-get row :samples-ts)) "}"))

(defun nl-llm-cli--csv-cell (value)
  "Quote VALUE as a CSV string cell."
  (concat "\"" (replace-regexp-in-string "\"" "\"\""
                                           (format "%s" (or value ""))) "\""))

(defun nl-llm-cli--sql-value (value)
  "Render VALUE as a b13726 `llama-bench' quoted SQL value."
  (concat "'" (if (eq value t) "1"
                 (if (null value) "0" (format "%s" value))) "'"))

(defun nl-llm-cli-bench-format (rows format &optional options backend)
  "Format benchmark ROWS as md, csv, json, jsonl, or sql.

For markdown, optional OPTIONS and BACKEND select the columns as llama-bench
does for its test parameters and backend."
  (unless rows (error "No benchmark rows"))
  (let* ((md-fields (and (eq format 'md) backend
                         (nl-llm-cli-bench-md-fields options backend)))
         (keys (if md-fields
                   (mapcar (lambda (field)
                             (intern (concat ":"
                                             (replace-regexp-in-string
                                              "_" "-" field))))
                           md-fields)
                 (nl-llm-cli--bench-keys (car rows))))
         (keys (if (eq format 'md)
                   (cl-remove-if (lambda (key)
                                   (memq key '(:build-commit :build-number))) keys)
                 keys))
         (names (or md-fields (mapcar #'nl-llm-cli--bench-field-name keys))))
    (pcase format
      ('json
       (concat "[\n"
               (mapconcat (lambda (row)
                            (nl-llm-cli--bench-json-object row keys))
                          rows ",\n")
               "\n]\n"))
      ('jsonl
       (concat (mapconcat (lambda (row)
                            (nl-llm-cli--bench-jsonl-object row keys))
                          rows "\n")
               "\n"))
      ('csv
       (concat (mapconcat #'identity names ",") "\n"
               (mapconcat
                (lambda (row)
                  (mapconcat
                   (lambda (key)
                     (nl-llm-cli--csv-cell
                      (nl-llm-cli--bench-text-value
                       (nl-llm-cli--bench-field-name key)
                       (plist-get row key))))
                   keys ","))
                rows "\n")
               "\n"))
      ('md
       (concat (nl-llm-cli--bench-md-header names)
               (mapconcat (lambda (row)
                            (nl-llm-cli--bench-md-row row keys))
                          rows "")
               (or (nl-llm-cli--bench-md-footer (car rows)) "")))
      ('sql
       (concat (nl-llm-cli-bench-sql-header names)
               (mapconcat
                (lambda (row)
                  (format "INSERT INTO llama_bench (%s) VALUES (%s);"
                          (mapconcat #'identity names ", ")
                          (mapconcat
                           (lambda (key)
                             (nl-llm-cli--sql-value
                              (nl-llm-cli--bench-text-value
                               (nl-llm-cli--bench-field-name key)
                               (plist-get row key))))
                           keys ", ")))
                rows "\n")
               "\n"))
      (_ (error "Unsupported benchmark format: %S" format)))))

(defun nl-llm-cli-bench-run (backend prompt dimensions &optional iterations)
  "Run PROMPT over BACKEND for every DIMENSIONS combination.

ITERATIONS defaults to one. Each result plist includes model name, prompt and
generated token counts, mean milliseconds, throughput, sample durations, and
the llama-bench aggregate fields."
  (let ((count (or iterations 1)) rows)
    (when (< count 1) (error "Benchmark iteration count must be positive"))
    (dolist (parameters (nl-llm-cli-bench-matrix dimensions) (nreverse rows))
      (let ((generated 0) samples-ns
            (prompt-count
             (length (nl-llm-cli--call backend :tokenize prompt))))
        (dotimes (_iteration count)
          (let ((start (float-time)))
            (let* ((completion (nl-llm-cli-complete backend prompt parameters))
                   (generation (plist-get completion :generation))
                   (runtime-ms (plist-get (plist-get generation :timings)
                                          :generation-ms)))
              (setq generated (length (plist-get completion :token-ids)))
              (push (max 1 (if (numberp runtime-ms)
                               (floor (* 1000000.0 runtime-ms))
                             (floor (* 1000000000.0 (- (float-time) start)))))
                    samples-ns))))
        (setq samples-ns (nreverse samples-ns))
        (let* ((stats (nl-llm-cli-bench-summarize
                       samples-ns (+ prompt-count generated)))
               (model (nl-llm-cli--call backend :model-info))
               (name (if (listp model) (plist-get model :name) model)))
          (push (append (list :model (or name "unknown")
                              :prompt-tokens prompt-count
                              :generation-tokens generated
                              :iterations count
                              :samples-ns samples-ns
                              :mean-ms (/ (plist-get stats :avg-ns) 1000000.0)
                              :tokens-per-second (plist-get stats :avg-ts))
                        stats
                        parameters)
                rows))))))

(provide 'nl-llm-cli)
;;; nl-llm-cli.el ends here

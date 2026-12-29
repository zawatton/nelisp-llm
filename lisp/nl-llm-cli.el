;;; nl-llm-cli.el --- terminal chat and completion front ends  -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'cl-lib)
(require 'subr-x)

(cl-defstruct (nl-llm-cli-session (:constructor nl-llm-cli--session-create))
  backend options messages last-generation pending-text)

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

(defun nl-llm-cli-session-turn (session user-text &optional callback)
  "Generate one turn for USER-TEXT in SESSION and return display text.

CALLBACK, when non-nil, receives each generated token id."
  (let* ((backend (nl-llm-cli-session-backend session))
         (options (nl-llm-cli-session-options session))
         (messages (nl-llm-cli-session-messages session))
         (initial (plist-get options :initial-prompt))
         (pending (nl-llm-cli-session-pending-text session))
         (user (concat (or pending "") (if initial (concat initial user-text) user-text)))
         (history (append (reverse (copy-sequence messages))
                          (list (list :role "user" :content user))))
         (prompt (nl-llm-cli--call backend :render history))
         (prompt-ids (nl-llm-cli--call backend :tokenize prompt))
         (marker (plist-get options :reverse-prompt))
         reverse-stop (tail "")
         generated-reversed
         (on-token (lambda (token &rest _metadata)
                     (let* ((token-ids (if (listp token) token (list token)))
                            (piece (nl-llm-cli--call backend :detokenize token-ids))
                            (window (concat tail piece)))
                       (dolist (id token-ids) (push id generated-reversed))
                       (when callback (funcall callback token))
                       (when (and (stringp marker) (not (string-empty-p marker))
                                  (string-match-p (regexp-quote marker) window))
                         (setq reverse-stop t)
                         (throw 'nl-llm-cli--reverse-stop nil))
                       (when (and (stringp marker) (> (length marker) 1))
                         (setq tail (substring window
                                               (max 0 (- (length window)
                                                         (1- (length marker))))))))))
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
         (reasoning (plist-get parts :reasoning-content))
         (content (plist-get parts :content))
         (shown (nl-llm-cli--display-text
                 session (if (plist-get options :show-reasoning)
                             (concat reasoning content) content))))
    (setf (nl-llm-cli-session-pending-text session) nil)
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
           (format "User:\n%s\n\nAssistant:\n%s%s%s\n"
                   user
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
    (funcall writer "Chat history cleared.") t)
   ((string-prefix-p "/regen" input)
    (let ((messages (nl-llm-cli-session-messages session)))
      (if (and (consp (cdr messages))
               (equal (plist-get (car messages) :role) "assistant")
               (equal (plist-get (cadr messages) :role) "user"))
          (let ((user (plist-get (cadr messages) :content)))
            (setf (nl-llm-cli-session-messages session) (cddr messages))
            (funcall writer (nl-llm-cli-session-turn session user))
            t)
        (funcall writer "No message to regenerate.") t)))
   ((string-prefix-p "/read " input)
    (let ((path (string-trim (substring input 6))))
      (if (nl-llm-cli--stage-text-file session path)
          (funcall writer (format "Loaded text from '%s'" path))
        (funcall writer (format "file does not exist or cannot be opened: '%s'" path))))
    t)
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
                  (funcall writer (format "Loaded text from '%s'" path))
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
      (setq sum (+ sum (nl-llm-cli--float32-round
                        (exp (nl-llm-cli--float32-round
                              (- (nl-llm-cli--float32-round (aref test index))
                                 maximum)))))))
    (let* ((log-sum-exp (nl-llm-cli--float32-round (log sum)))
           (max-log-z (nl-llm-cli--float32-round (+ maximum log-sum-exp))))
      (dotimes (index count)
        (let ((base-log-prob (aref base index)))
          (when (> base-log-prob -16.0)
            (let* ((probability (nl-llm-cli--float32-round (exp base-log-prob)))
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

(defun nl-llm-cli--float32-round (number)
  "Round finite NUMBER to the nearest IEEE-754 binary32 value."
  (if (= number 0.0) number
    (let* ((magnitude (abs number))
           (exponent (floor (/ (log magnitude) (log 2.0))))
           (power (expt 2.0 exponent)))
      (while (>= magnitude (* 2.0 power))
        (setq exponent (1+ exponent) power (* power 2.0)))
      (while (< magnitude power)
        (setq exponent (1- exponent) power (/ power 2.0)))
      (let* ((step (if (< magnitude 1.1754943508222875e-38)
                       (expt 2.0 -149)
                     (expt 2.0 (- exponent 23))))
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

DIMENSIONS is a plist from parameter keys to lists of values."
  (let ((rows (list nil)))
    (while dimensions
      (let ((key (pop dimensions))
            (values (pop dimensions))
            (next nil))
        (unless values (error "Benchmark dimension %s has no values" key))
        (dolist (row rows)
          (dolist (value values)
            (push (plist-put (copy-sequence row) key value) next)))
        (setq rows (nreverse next))))
    rows))

(defun nl-llm-cli--bench-keys (row)
  "Return regular benchmark fields in ROW order, excluding sample arrays."
  (let ((rest row) keys)
    (while rest
      (let ((key (pop rest)))
        (unless (memq key '(:samples-ns :samples-ts))
          (push key keys)))
      (pop rest))
    (nreverse keys)))

(defun nl-llm-cli--json-quote (text)
  "Return TEXT as a JSON string literal."
  (let ((index 0) (length (length text)) pieces)
    (while (< index length)
      (let ((char (aref text index)))
        (push (cond ((= char ?\") "\\\"")
                    ((= char ?\\) "\\\\")
                    ((= char ?\n) "\\n")
                    ((= char ?\r) "\\r")
                    ((= char ?\t) "\\t")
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
        ((or (member field nl-llm-cli-bench-json-integer-fields)
             (member field nl-llm-cli-bench-json-float-fields))
         (if (numberp value) (number-to-string value) (format "%s" value)))
        (t (nl-llm-cli--json-quote (format "%s" (or value ""))))))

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
                    (value (format "%s" (or (plist-get row key) ""))))
               (concat " " (nl-llm-cli--bench-md-pad
                            value (if (equal field "t/s") (1+ width) width)) " |")))
           keys "")
          "\n"))

(defun nl-llm-cli--bench-json-array (values)
  "Render VALUES as a b13726 benchmark JSON array."
  (concat "[ " (mapconcat #'nl-llm-cli--json-value values ", ") " ]"))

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

(defun nl-llm-cli-bench-format (rows format)
  "Format benchmark ROWS as md, csv, json, jsonl, or sql."
  (unless rows (error "No benchmark rows"))
  (let* ((keys (nl-llm-cli--bench-keys (car rows)))
         (names (mapcar #'nl-llm-cli--bench-field-name keys)))
    (pcase format
      ('json (concat "[\n"
                     (mapconcat (lambda (row) (nl-llm-cli--bench-json-object row keys))
                                rows ",\n")
                     "\n]\n"))
      ('jsonl (concat
               (mapconcat (lambda (row)
                            (nl-llm-cli--bench-jsonl-object row keys)) rows "\n")
               "\n"))
      ('csv (concat (mapconcat #'identity names ",") "\n"
                    (mapconcat
                     (lambda (row)
                       (mapconcat (lambda (key)
                                    (nl-llm-cli--csv-cell (plist-get row key)))
                                  keys ",")) rows "\n") "\n"))
      ('md (concat (nl-llm-cli--bench-md-header names)
                   (mapconcat (lambda (row)
                                (nl-llm-cli--bench-md-row row keys)) rows "")))
      ('sql (concat
             (nl-llm-cli-bench-sql-header names)
             (mapconcat
              (lambda (row)
                (format "INSERT INTO llama_bench (%s) VALUES (%s);"
                        (mapconcat #'identity names ", ")
                        (mapconcat (lambda (key)
                                     (nl-llm-cli--sql-value (plist-get row key)))
                                   keys ", "))) rows "\n") "\n"))
      (_ (error "Unsupported benchmark format: %S" format)))))

(defun nl-llm-cli-bench-run (backend prompt dimensions &optional iterations)
  "Run PROMPT over BACKEND for every DIMENSIONS combination.

ITERATIONS defaults to one. Each result plist includes model name, prompt and
generated token counts, mean milliseconds, and generated tokens per second."
  (let ((count (or iterations 1)) rows)
    (when (< count 1) (error "Benchmark iteration count must be positive"))
    (dolist (parameters (nl-llm-cli-bench-matrix dimensions) (nreverse rows))
      (let ((start (float-time)) (generated 0))
        (dotimes (_iteration count)
          (setq generated
                (length (plist-get (nl-llm-cli-complete backend prompt parameters)
                                   :token-ids))))
        (let* ((elapsed (- (float-time) start))
               (model (nl-llm-cli--call backend :model-info))
               (name (if (listp model) (plist-get model :name) model)))
          (push (append (list :model (or name "unknown")
                              :prompt-tokens (length
                                              (nl-llm-cli--call backend :tokenize prompt))
                              :generation-tokens generated
                              :iterations count
                              :mean-ms (* 1000.0 (/ elapsed count))
                              :tokens-per-second
                              (if (> elapsed 0)
                                  (/ (* generated count) elapsed) 0.0))
                        parameters)
                rows))))))

(provide 'nl-llm-cli)
;;; nl-llm-cli.el ends here

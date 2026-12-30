;;; cli-front-test.el --- deterministic chat and completion backend tests -*- lexical-binding: t; -*-

(require 'cl-lib)
(require 'subr-x)
(load (expand-file-name "../lisp/nl-llm-cli.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)
(load (expand-file-name "../tools/llm.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)

(defvar nl-llm-cli-front--failures 0)
(defconst nl-llm-cli-front--directory
  (file-name-directory (or load-file-name buffer-file-name default-directory)))

(defun nl-llm-cli-front--check (name value)
  (princ (format "%-36s %s\n" name (if value "PASS" "FAIL")))
  (unless value (setq nl-llm-cli-front--failures
                      (1+ nl-llm-cli-front--failures))))

(defun nl-llm-cli-front--read-file (path)
  "Read the test file at PATH."
  (with-temp-buffer (insert-file-contents path) (buffer-string)))

(defconst nl-llm-cli-front--test-directory
  (file-name-directory (or load-file-name buffer-file-name default-directory)))

(defun nl-llm-cli-front--logit-backend ()
  "Return a deterministic two-token backend for evaluation tests."
  (list :model-info (lambda () '(:name "two-token"))
        :tokenize (lambda (text) (mapcar (lambda (char) (if (= char ?b) 1 0))
                                         (string-to-list text)))
        :detokenize (lambda (ids) (mapconcat (lambda (id) (if (= id 1) "b" "a"))
                                             ids ""))
        :render (lambda (messages) (mapconcat (lambda (m) (plist-get m :content))
                                              messages "\n"))
        :generate (lambda (_ids _params callback)
                    (funcall callback 0) '(:stop-reason "eos"))
        :logits (lambda (ids)
                  (vconcat (mapcar (lambda (_id) [2.0 0.0]) ids)))
        :embed (lambda (_text) "")))

(defun nl-llm-cli-front--backend ()
  "Return a deterministic backend that emits fixed assistant text."
  (let ((output "ready<think>secret</think> STOP")
        (last-messages nil))
    (list :model-info (lambda () '(:name "deterministic"))
          :render (lambda (messages)
                    (setq last-messages messages)
                    (mapconcat (lambda (message)
                                 (concat (plist-get message :role) ":"
                                         (plist-get message :content)))
                               messages "\n"))
          :tokenize (lambda (text) (string-to-list text))
          :detokenize (lambda (ids) (apply #'string ids))
          :generate (lambda (_ids _parameters callback)
                      (mapc callback (string-to-list output))
                      '(:stop-reason "eos" :timings (:generation-ms 1.0)))
          :logits (lambda (_ids) "")
          :embed (lambda (_text) "")
          :last-messages (lambda () last-messages))))

(let* ((backend (nl-llm-cli-front--backend))
       (session (nl-llm-cli-session-new
                 backend '(:system-prompt "system rule" :reverse-prompt " STOP"
                           :color t :isatty nil)))
       (tokens nil)
       (answer (nl-llm-cli-session-turn session "hello" (lambda (id) (push id tokens))))
       (history (nl-llm-cli-session-messages session))
       (rendered-history (funcall (plist-get backend :last-messages))))
  (nl-llm-cli-front--check "system prompt and reverse stop"
                           (equal answer "ready"))
  (nl-llm-cli-front--check "reasoning hidden by default"
                           (not (string-match-p "secret" answer)))
  (nl-llm-cli-front--check "colors off without tty"
                           (not (string-match-p "\e\\[" answer)))
  (nl-llm-cli-front--check "token callback receives every token"
                           (= (length tokens)
                              (length "ready<think>secret</think> STOP")))
  (nl-llm-cli-front--check "history stores user and assistant"
                           (and (equal (plist-get (car history) :role) "assistant")
                                (equal (plist-get (car history) :reasoning-content)
                                       "secret")
                                (equal (plist-get (car history) :content) "ready")
                                (equal (plist-get (cadr history) :content) "hello")
                                (= (length history) 3)))
  (nl-llm-cli-front--check "generation result retained"
                           (equal (plist-get (nl-llm-cli-session-last-generation session)
                                             :stop-reason)
                                  "reverse-prompt"))
  (nl-llm-cli-front--check "system prompt rendered first"
                           (and (equal (plist-get (car rendered-history) :role) "system")
                                (equal (plist-get (cadr rendered-history) :content)
                                       "hello"))))

(let ((backend (nl-llm-cli-front--backend)) observed)
  (setq backend
        (plist-put backend :generate
                   (lambda (_ids parameters callback)
                     (setq observed parameters)
                     (funcall callback 0)
                     '(:stop-reason "eos"))))
  (let ((session (nl-llm-cli-session-new
                  backend '(:prompt-cache "cache.gguf" :prompt-cache-ro t))))
    (nl-llm-cli-session-turn session "question")
    (nl-llm-cli-front--check
     "model cache options reach backend hook"
     (and (equal (plist-get observed :prompt-cache) "cache.gguf")
          (plist-get observed :prompt-cache-ro)))))

(let ((backend (nl-llm-cli-front--backend)))
  (setq backend
        (plist-put
         backend :generate
         (lambda (_ids _parameters callback)
           (mapc callback (string-to-list "content"))
           '(:stop-reason "eos" :timings (:generation-ms 1.0)
             :reasoning-content "structured reasoning" :content "backend answer"))))
  (let* ((session (nl-llm-cli-session-new backend '(:show-reasoning t)))
         (shown (nl-llm-cli-session-turn session "question"))
         (assistant (car (nl-llm-cli-session-messages session))))
    (nl-llm-cli-front--check
     "backend reasoning metadata bypasses model tag parsing"
     (and (equal shown "structured reasoningbackend answer")
          (equal (plist-get assistant :reasoning-content) "structured reasoning")
          (equal (plist-get assistant :content) "backend answer")))))

(let ((inputs (list "alpha" "beta" ".")))
  (nl-llm-cli-front--check
   "multiline input joins lines"
   (equal (nl-llm-cli-read-multiline
           (lambda (_prompt) (prog1 (car inputs) (setq inputs (cdr inputs)))))
          "alpha\nbeta")))

(let* ((backend (nl-llm-cli-front--backend))
       (calls 0)
       (result (nl-llm-cli-complete backend "plain prompt" '(:max-tokens 3)
                                    (lambda (_id) (setq calls (1+ calls))))))
  (nl-llm-cli-front--check "plain completion returns text and stop data"
                           (and (equal (plist-get result :text)
                                       "ready<think>secret</think> STOP")
                                (equal (plist-get (plist-get result :generation)
                                                  :stop-reason) "eos")
                                (= calls (length (plist-get result :token-ids))))))

(let* ((backend (nl-llm-cli-front--backend))
       (calls 0)
       (result (nl-llm-cli-complete backend "plain prompt"
                                    '(:antiprompt (" STOP"))
                                    (lambda (_id) (setq calls (1+ calls))))))
  (nl-llm-cli-front--check
   "plain completion stops at split antiprompt"
   (and (equal (plist-get result :text) "ready<think>secret</think>")
        (equal (plist-get (plist-get result :generation) :stop-reason)
               "reverse-prompt")
        (= calls (length "ready<think>secret</think> STOP")))))

(let* ((backend (nl-llm-cli-front--backend))
       (output "")
       (result (nl-llm-completion-main
                backend (list "-m" "probe.gguf" "-p" "question"
                              "--reverse-prompt" " STOP")
                (lambda (text) (setq output (concat output text))))))
  (nl-llm-cli-front--check
   "completion parser antiprompt reaches generator"
   (and (equal output "ready<think>secret</think>")
        (equal (plist-get (plist-get result :generation) :stop-reason)
               "reverse-prompt"))))

(let ((backend (nl-llm-cli-front--backend)) observed)
  (setq backend
        (plist-put backend :generate
                   (lambda (_ids parameters _callback)
                     (setq observed parameters)
                     '(:stop-reason "eos"))))
  (nl-llm-completion-main
   backend '("--prompt" "question" "--prompt-cache" "cache.gguf"
             "--prompt-cache-ro" "--interactive" "--grp-attn-n" "4"
             "--grp-attn-w" "16")
   #'ignore)
  (nl-llm-cli-front--check
   "completion options reach backend generation"
   (and (equal (plist-get observed :path_prompt_cache) "cache.gguf")
        (plist-get observed :prompt_cache_ro)
        (plist-get observed :interactive)
        (= (plist-get observed :grp_attn_n) 4)
        (= (plist-get observed :grp_attn_w) 16))))

(let* ((backend (nl-llm-cli-front--backend))
       (session (nl-llm-cli-session-new backend '(:show-reasoning t :color t :isatty t)))
       (shown (nl-llm-cli-session-turn session "question")))
  (nl-llm-cli-front--check "reasoning visible and color on a tty"
                           (and (string-match-p "secret" shown)
                                (not (string-match-p "<think>" shown))
                                (string-prefix-p "\e[32m" shown))))

(let* ((calls 0)
       (backend
       (list :model-info (lambda () '(:name "reverse-test"))
             :render (lambda (messages)
                       (mapconcat (lambda (message) (plist-get message :content))
                                  messages "\n"))
             :tokenize (lambda (text) (string-to-list text))
             :detokenize (lambda (ids)
                           (mapconcat #'char-to-string ids ""))
             :generate (lambda (_ids _options callback)
                         (dolist (char (string-to-list "answerSTOPtail"))
                           (setq calls (1+ calls))
                           (funcall callback char))
                         '(:stop-reason "eos"))))
       result)
  (let ((session (nl-llm-cli-session-new backend '(:reverse-prompt "STOP"))))
    (setq result (nl-llm-cli-session-turn session "question"))
    (nl-llm-cli-front--check "reverse prompt stops generation callback"
                             (and (equal result "answer")
                                  (= calls 10)
                                  (equal (plist-get
                                          (nl-llm-cli-session-last-generation session)
                                          :stop-reason)
                                         "reverse-prompt")))))

(let* ((backend (nl-llm-cli-front--backend))
       (prompt-file (make-temp-file "nl-llm-cli-prompt-"))
       (log-file (make-temp-file "nl-llm-cli-session-"))
       session log-text log-was-truncated)
  (unwind-protect
      (progn
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region "file prompt" nil prompt-file nil 'silent)
          (write-region "stale session log" nil log-file nil 'silent))
        (setq session (nl-llm-cli-session-new
                       backend (list :prompt-file prompt-file :session-log log-file)))
        (setq log-was-truncated
              (equal (nl-llm-cli-front--read-file log-file) ""))
        (nl-llm-cli-session-turn session "")
        (setq log-text (nl-llm-cli-front--read-file log-file))
        (nl-llm-cli-front--check "session log opens truncated like std::ofstream"
                                 log-was-truncated)
        (nl-llm-cli-front--check "prompt file and session log"
                                 (and (equal (plist-get
                                              (car (funcall (plist-get backend
                                                                       :last-messages)))
                                              :content)
                                             "file prompt")
                                      (equal log-text
                                             (concat "User:\nfile prompt\n\nAssistant:\n"
                                                     "[Start thinking]\n\nsecret"
                                                     "[End thinking]\n\nready STOP\n\n")))))
    (delete-file prompt-file)
    (delete-file log-file)))

(let* ((backend (nl-llm-cli-front--backend))
       (path (make-temp-file "nl-llm-cli-read-"))
       (log-file (make-temp-file "nl-llm-cli-read-log-"))
       (session (nl-llm-cli-session-new backend (list :session-log log-file)))
       messages loaded missing read-log)
  (unwind-protect
      (progn
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region "read content" nil path nil 'silent))
        (nl-llm-cli--command session (concat "/read " path)
                             (lambda (text) (setq loaded text)))
        (setq read-log (nl-llm-cli-front--read-file log-file))
        (nl-llm-cli-session-turn session "question")
        (setq messages (nl-llm-cli-session-messages session))
        (nl-llm-cli--command session "/read /tmp/no-such-nl-llm-file"
                             (lambda (text) (setq missing text)))
        (nl-llm-cli-front--check "read stages file text into the next turn"
                                 (and (equal loaded (format "Loaded text from '%s'" path))
                                      (string-match-p
                                       (regexp-quote
                                        (concat "--- File: " path
                                                " ---\nread contentquestion"))
                                       (plist-get (cadr messages) :content))))
        (nl-llm-cli-front--check "read command is written to session log"
                                 (equal read-log
                                        (format "User: Added text file: %s\n" path)))
        (nl-llm-cli-front--check "read reports missing file"
                                 (equal missing
                                        "file does not exist or cannot be opened: '/tmp/no-such-nl-llm-file'")))
    (delete-file path)
    (delete-file log-file)))

(let* ((backend (nl-llm-cli-front--backend))
       (directory (file-name-as-directory (make-temp-file "nl-llm-cli-glob-" t)))
       (log-file (make-temp-file "nl-llm-cli-glob-log-"))
       (session (nl-llm-cli-session-new backend (list :session-log log-file)))
       messages)
  (unwind-protect
      (let ((default-directory directory))
        (make-directory (expand-file-name "nested" directory))
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region "glob text" nil (expand-file-name "match.txt" directory)
                        nil 'silent)
          (write-region "skip" nil (expand-file-name "other.el" directory)
                        nil 'silent)
          (write-region "nested text" nil
                        (expand-file-name "nested/deep.txt" directory)
                        nil 'silent))
        (nl-llm-cli--command session "/glob *.txt" (lambda (_text) nil))
        (nl-llm-cli-front--check "glob match is written to session log"
                                 (string-match-p
                                  (regexp-quote
                                   (format "User: Added text file: %s\n"
                                           (expand-file-name "match.txt" directory)))
                                  (nl-llm-cli-front--read-file log-file)))
        (nl-llm-cli-session-turn session "question")
        (setq messages (nl-llm-cli-session-messages session))
        (nl-llm-cli-front--check "glob stages only matching text files"
                                 (and (string-match-p "match.txt" (plist-get
                                                                    (cadr messages)
                                                                    :content))
                                      (string-match-p "glob text" (plist-get
                                                                   (cadr messages)
                                                                   :content))
                                      (not (string-match-p "other.el" (plist-get
                                                                       (cadr messages)
                                                                       :content))))))
        (let ((default-directory directory))
          (nl-llm-cli--command session "/glob **/*.txt" (lambda (_text) nil)))
        (nl-llm-cli-session-turn session "again")
        (setq messages (nl-llm-cli-session-messages session))
        (nl-llm-cli-front--check "glob double star includes nested files"
                                 (string-match-p "nested/deep.txt"
                                                 (plist-get (cadr messages) :content))))
        (let ((default-directory directory))
          (nl-llm-cli--command session "/glob nested/*.txt" (lambda (_text) nil)))
        (nl-llm-cli-session-turn session "rooted glob")
        (setq messages (nl-llm-cli-session-messages session))
        (nl-llm-cli-front--check "glob literal directory prefix narrows traversal"
                                 (and (string-match-p "nested/deep.txt"
                                                      (plist-get (cadr messages) :content))
                                      (not (string-match-p "match.txt"
                                                           (plist-get (cadr messages) :content)))))
        (let* ((home (expand-file-name "home-root" directory))
               (home-child (expand-file-name "homeonly" home))
               (process-environment (cons (concat "HOME=" home)
                                          process-environment))
               (default-directory directory))
          (make-directory home-child t)
          (write-region "home glob" nil (expand-file-name "home.txt" home-child)
                        nil 'silent)
          (nl-llm-cli--command session "/glob ~/homeonly/*.txt" (lambda (_text) nil))
          (nl-llm-cli-session-turn session "home glob")
          (setq messages (nl-llm-cli-session-messages session))
          (nl-llm-cli-front--check "glob expands tilde in literal directory prefix"
                                   (and (string-match-p "home.txt"
                                                        (plist-get (cadr messages) :content))
                                        (string-match-p "home glob"
                                                        (plist-get (cadr messages) :content)))))
    (delete-directory directory t)
    (delete-file log-file))

(let* ((backend (nl-llm-cli-front--logit-backend))
       (ppl (nl-llm-cli-perplexity backend '(0 1)))
       (choice (nl-llm-cli-multiple-choice backend "p" '("a" "b") 0))
       (hello (nl-llm-cli-hellaswag backend "p" '("a" "b") 0))
       (wino (nl-llm-cli-winogrande backend "p" '("a" "b") 0))
       (kld (nl-llm-cli-kl-divergence [0.6931471805599453 0.0]
                                      [0.0 0.6931471805599453]))
       (log-z (+ 0.6931471805599453
                 (log (+ 1.0 (exp -0.6931471805599453)))))
       (log-p0 (- 0.6931471805599453 log-z))
       (log-p1 (- 0.0 log-z))
       (log-q0 (- 0.0 log-z))
       (log-q1 (- 0.6931471805599453 log-z))
       (expected-kld (+ (* (exp log-p0) (- log-p0 log-q0))
                        (* (exp log-p1) (- log-p1 log-q1)))))
  (nl-llm-cli-front--check "reference perplexity moments"
                           (let ((loss (- (nl-llm-cli-log-softmax [2.0 0.0] 1))))
                             (and (= (plist-get ppl :perplexity) (exp loss))
                                  (= (plist-get ppl :negative-log-likelihood) loss)
                                  (= (plist-get ppl :negative-log-likelihood-square-sum)
                                     (* loss loss)))))
  (nl-llm-cli-front--check "reference perplexity report lines"
                           (equal
                            (concat
                             (nl-llm-cli-perplexity-report
                              '(:tokens 3 :perplexity 1.0
                                :negative-log-likelihood 6.0
                                :negative-log-likelihood-square-sum 14.0))
                             (nl-llm-cli-perplexity-report
                              '(:tokens 3 :perplexity 1.0
                                :negative-log-likelihood 3.0
                                :negative-log-likelihood-square-sum 3.0)))
                            (nl-llm-cli-front--read-file
                             (expand-file-name "fixtures/perplexity-report.txt"
                                               nl-llm-cli-front--test-directory))))
  (nl-llm-cli-front--check "reference perplexity chunk line formats"
                           (equal
                            (concat
                             (nl-llm-cli-perplexity-chunk-report 3 4096 6.0 14.0 3 0)
                             (nl-llm-cli-perplexity-chunk-report 3 4096 6.0 14.0 3 1))
                            (nl-llm-cli-front--read-file
                             (expand-file-name "fixtures/perplexity-chunk-report.txt"
                                               nl-llm-cli-front--test-directory))))
  (nl-llm-cli-front--check "strided perplexity windows and cumulative formats"
                           (let* ((backend (nl-llm-cli-front--logit-backend))
                                  (ids (make-vector 8 0))
                                  (compact (nl-llm-cli-perplexity-strided
                                            backend ids 4 2 nil 0))
                                  (rows (nl-llm-cli-perplexity-strided
                                         backend ids 4 2 nil 1)))
                             (and (= (plist-get compact :tokens) 4)
                                  (= (length (plist-get compact :chunks)) 2)
                                  (equal (mapconcat #'identity
                                                    (plist-get compact :chunks) "")
                                         "[1]1.1353,[2]1.1353,")
                                  (equal (mapconcat #'identity
                                                    (plist-get rows :chunks) "")
                                         "       0  1.1353\n       2  1.1353\n"))))
  (nl-llm-cli-front--check "multiple choice continuation score"
                           (and (plist-get choice :correct)
                                (= (plist-get choice :selected) 0)))
  (nl-llm-cli-front--check "HellaSwag and WinoGrande wrappers"
                           (and (eq (plist-get hello :task) 'hellaswag)
                                (eq (plist-get wino :task) 'winogrande)))
  (nl-llm-cli-front--check "KL reference direction" (= kld expected-kld))
  (nl-llm-cli-front--check
   "quantized KL base-logprob decode and score"
   (let* ((packed (unibyte-string 0 0 128 62 0 0 128 191
                                  0 0 2 0 4 0))
          (base (nl-llm-cli-kl-decode-base-row packed)))
     (and (= (aref base 0) -1.0)
          (= (aref base 1) -0.5)
          (= (aref base 2) 0.0)
          (< (abs (- (nl-llm-cli-kl-divergence-from-base-logprobs
                      packed [1.0 0.0 -1.0])
                     2.740167409181595))
             1e-12))))
  (nl-llm-cli-front--check
   "llama-eval Wilson interval reference formula"
   (let ((zero (nl-llm-cli-wilson-interval 0 0))
         (half (nl-llm-cli-wilson-interval 5 10))
         (custom (nl-llm-cli-wilson-interval 5 10 1.0)))
     (and (equal zero '(0.0 1.0))
          (< (abs (- (car half) 0.2365895936154873)) 1e-15)
          (< (abs (- (cadr half) 0.7634104063845127)) 1e-15)
          (< (abs (- (car custom) 0.3492443277111182)) 1e-15)
          (< (abs (- (cadr custom) 0.6507556722888818)) 1e-15))))
  (nl-llm-cli-front--check "little-endian f32 decoding"
                           (= (nl-llm-cli--f32-le-at (unibyte-string 0 0 128 63) 0)
                              1.0)))

(let* ((backend (nl-llm-cli-front--logit-backend))
       (raw (nl-llm-cli-multiple-choice backend "a" '("b" "aab") 1))
       (hellaswag (nl-llm-cli-hellaswag backend "a" '("b" "aab") 1))
       (winogrande (nl-llm-cli-winogrande backend "a" '("b" "aab") 1)))
  (nl-llm-cli-front--check "multiple choice uses reference mean likelihood"
                           (and (= (plist-get raw :selected) 1)
                                (= (plist-get hellaswag :selected) 1)
                                (= (plist-get winogrande :selected) 1)
                                (= (plist-get (car (plist-get raw :scores))
                                              :selection-score)
                                   (/ (plist-get (car (plist-get raw :scores))
                                                 :log-likelihood)
                                      (plist-get (car (plist-get raw :scores)) :tokens)))
                                (numberp (plist-get
                                          (cadr (plist-get hellaswag :scores))
                                          :selection-score)))))

(let* ((hella (nl-llm-cli-read-hellaswag
               (nl-llm-cli-front--read-file
                (expand-file-name "fixtures/hellaswag-small.txt"
                                  nl-llm-cli-front--test-directory))))
       (wino (nl-llm-cli-read-winogrande
              (nl-llm-cli-front--read-file
               (expand-file-name "fixtures/winogrande-small.csv"
                                 nl-llm-cli-front--test-directory))))
       (backend (nl-llm-cli-front--logit-backend))
       (hella-score (nl-llm-cli-hellaswag-score-task backend (car hella)))
       (wino-score (nl-llm-cli-winogrande-score-task backend (car wino)))
       (task (car wino)))
  (nl-llm-cli-front--check "reference HellaSwag six-line reader"
                           (and (= (length hella) 1)
                                (= (plist-get (car hella) :label) 1)
                                (= (length (plist-get (car hella) :endings)) 4)))
  (nl-llm-cli-front--check "reference WinoGrande CSV reader"
                           (and (= (length wino) 1)
                                (equal (plist-get task :prefix)
                                       "Sarah, the surgeon was better than Maria so ")
                                (equal (plist-get task :choices) '("Sarah" "Maria"))
                                (= (plist-get task :answer) 1)))
  (nl-llm-cli-front--check "parsed tasks connect to logits scoring"
                           (and (eq (plist-get hella-score :task) 'hellaswag)
                                (eq (plist-get wino-score :task) 'winogrande)
                                (= (length (plist-get hella-score :scores)) 4)
                                (= (length (plist-get wino-score :scores)) 2))))

(let* ((seen nil)
       (backend (list :tokenize (lambda (text)
                                  (push text seen)
                                  (string-to-list text))
                      :logits (lambda (ids)
                                (vconcat (mapcar (lambda (_id)
                                                   (make-vector 128 0.0))
                                                 ids)))))
      score)
  (setq score
        (nl-llm-cli-winogrande-score-task
         backend '(:prefix "A " :suffix " end" :choices ("x" "yz") :answer 0)))
  (nl-llm-cli-front--check
   "WinoGrande tokenizes full choice and trailing context"
   (and (equal (nreverse seen) '("A x end" "A yz end" "A x" "A yz"))
        (equal (mapcar (lambda (entry) (plist-get entry :tokens))
                       (plist-get score :scores))
               '(3 3)))))

(let* ((backend (list :tokenize #'string-to-list
                     :logits (lambda (ids)
                               (vconcat (mapcar (lambda (_id)
                                                  (make-vector 128 0.0))
                                                ids)))))
       (score (nl-llm-cli-winogrande-score-task
               backend '(:prefix "A " :suffix "!" :choices ("x" "yz") :answer 1))))
  (nl-llm-cli-front--check "WinoGrande short context scores choice tokens"
                           (equal (mapcar (lambda (entry) (plist-get entry :tokens))
                                          (plist-get score :scores))
                                  '(1 2))))

(let* ((seen nil)
       (backend (list :tokenize (lambda (text) (push text seen)
                                  (string-to-list text))
                      :logits (lambda (ids)
                                (vconcat (mapcar (lambda (_id)
                                                   (make-vector 128 0.0))
                                                 ids)))))
       (score (nl-llm-cli-hellaswag-score-task
               backend '(:context "ctx" :endings ("a" "b" "c" "d") :label 1))))
  (nl-llm-cli-front--check
   "HellaSwag tokenizes spaced full endings"
   (and (equal (nreverse seen) '("ctx a" "ctx b" "ctx c" "ctx d"))
        (= (plist-get score :common-prefix) 4)
        (equal (mapcar (lambda (entry) (plist-get entry :tokens))
                       (plist-get score :scores))
               '(1 1 1 1)))))

(nl-llm-cli-front--check "reference CSV quote state machine"
                          (and
                           (equal (nl-llm-cli--csv-fields
                                   "a,\"b,c\",\"d\"\"e\"")
                                  '("a" "b,c" "d\"e"))
                           (equal (nl-llm-cli--csv-fields "ab\"cd,\"x\"tail")
                                  '("ab\"cd" "xtail"))
                           (equal (nl-llm-cli--csv-fields "\"unterminated,x")
                                  '("unterminated,x"))
                           (equal (nl-llm-cli--csv-fields "\"\",z,")
                                  '("" "z" ""))))

(let* ((matrix (nl-llm-cli-bench-matrix '(:threads (1 2) :ctx-size (64 128))))
       (rows '((:model "tiny" :tokens 2) (:model "wide" :tokens 3))))
  (nl-llm-cli-front--check "benchmark parameter Cartesian product"
                           (and (= (length matrix) 4)
                                (equal (car matrix) '(:threads 1 :ctx-size 64))
                                (equal (car (last matrix))
                                       '(:threads 2 :ctx-size 128))))
  (nl-llm-cli-front--check "benchmark output format set"
                           (and (string-match-p "^| model"
                                                (nl-llm-cli-bench-format rows 'md))
                                (string-prefix-p "model,tokens\n"
                                                 (nl-llm-cli-bench-format rows 'csv))
                                (string-prefix-p "[\n  {\n    \"model\": \"tiny\""
                                                 (nl-llm-cli-bench-format rows 'json))
                                (string-prefix-p "{\"model\": \"tiny\""
                                                 (nl-llm-cli-bench-format rows 'jsonl))
                                (string-match-p "INSERT INTO llama_bench"
                                                (nl-llm-cli-bench-format rows 'sql)))))

(nl-llm-cli-front--check
 "benchmark matrix expands reference integer ranges"
 (equal (nl-llm-cli-bench-matrix
         '(:threads "1-5+2" :n-gpu-layers "-1,2"))
        '((:threads 1 :n-gpu-layers -1)
          (:threads 1 :n-gpu-layers 2)
          (:threads 3 :n-gpu-layers -1)
          (:threads 3 :n-gpu-layers 2)
          (:threads 5 :n-gpu-layers -1)
          (:threads 5 :n-gpu-layers 2))))

(nl-llm-cli-front--check
 "benchmark CSV quotes every value cell"
 (equal (nl-llm-cli-bench-format
         '((:model "tiny" :tokens 2) (:model "wide" :tokens 3)) 'csv)
        (concat "model,tokens\n\"tiny\",\"2\"\n\"wide\",\"3\"\n")))

(let* ((arrays
        (with-temp-buffer
          (insert-file-contents
           (expand-file-name "fixtures/llama-bench-sample-arrays.txt"
                             nl-llm-cli-front--directory))
          (split-string (buffer-string) "\n" t)))
       (row '((:model "tiny" :tokens 2 :samples-ns (10 20)
               :samples-ts (4.0 5.0 120.346696 0.504647
                             0.000000123456789 1000000000.0)))))
  (nl-llm-cli-front--check
   "benchmark JSON includes separate sample arrays"
   (equal (nl-llm-cli-bench-format row 'json)
          (concat "[\n  {\n    \"model\": \"tiny\",\n"
                  "    \"tokens\": \"2\",\n"
                  "    \"samples_ns\": " (car arrays) ",\n"
                  "    \"samples_ts\": " (cadr arrays) "\n  }\n]\n")))
  (nl-llm-cli-front--check
   "benchmark JSONL includes separate sample arrays"
   (equal (nl-llm-cli-bench-format row 'jsonl)
          (concat "{\"model\": \"tiny\", \"tokens\": \"2\", "
                  "\"samples_ns\": " (car arrays) ", "
                  "\"samples_ts\": " (cadr arrays) "}\n"))))

(nl-llm-cli-front--check
 "benchmark JSON follows reference field types"
 (equal (nl-llm-cli-bench-format
         '((:build-number "5163" :cpu-strict "0" :avg-ts "7324.546977"
            :cpu-info "CPU")) 'json)
        (concat "[\n  {\n    \"build_number\": 5163,\n"
                "    \"cpu_strict\": false,\n"
                "    \"avg_ts\": 7324.546977,\n"
                "    \"cpu_info\": \"CPU\",\n"
                "    \"samples_ns\": [  ],\n"
                "    \"samples_ts\": [  ]\n  }\n]\n")))

(nl-llm-cli-front--check
 "benchmark floating results use std::to_string precision"
 (let* ((fixture
         (with-temp-buffer
           (insert-file-contents
            (expand-file-name "fixtures/llama-bench-sample-arrays.txt"
                              nl-llm-cli-front--directory))
           (split-string (buffer-string) "\n" t)))
        (floats (split-string (nth 2 fixture) ",")))
   (and (equal (nl-llm-cli-bench-format '((:avg-ts 4.0 :stddev-ts 0.5)) 'json)
             (concat "[\n  {\n    \"avg_ts\": " (car floats) ",\n"
                     "    \"stddev_ts\": " (cadr floats) ",\n"
                     "    \"samples_ns\": [  ],\n"
                     "    \"samples_ts\": [  ]\n  }\n]\n"))
      (equal (nl-llm-cli-bench-format '((:avg-ts 4.0 :stddev-ts 0.5)) 'csv)
             (concat "avg_ts,stddev_ts\n\"" (car floats) "\",\""
                     (cadr floats) "\"\n"))
      (string-match-p
       (concat "VALUES ('" (car floats) "', '" (cadr floats) "');")
       (nl-llm-cli-bench-format '((:avg-ts 4.0 :stddev-ts 0.5)) 'sql)))))

(nl-llm-cli-front--check
 "llama-bench CSV header matches reference"
 (with-temp-buffer
   (insert-file-contents
    (expand-file-name "fixtures/llama-bench-csv-header.txt"
                      nl-llm-cli-front--directory))
   (equal (buffer-string) (nl-llm-cli-bench-csv-header))))

(let* ((fields nl-llm-cli-bench-csv-reference-fields)
       (row (apply #'append
                   (mapcar (lambda (field)
                             (list (intern (concat ":"
                                                   (replace-regexp-in-string
                                                    "_" "-" field))) field))
                           (reverse fields)))))
  (nl-llm-cli-front--check
   "full benchmark row uses reference field order"
   (equal (nl-llm-cli--bench-keys row)
          (mapcar (lambda (field)
                    (intern (concat ":" (replace-regexp-in-string "_" "-" field))))
                  fields)))
  (nl-llm-cli-front--check
   "full benchmark CSV uses reference field order"
   (string-prefix-p (concat (nl-llm-cli-bench-csv-header) "\"")
                    (nl-llm-cli-bench-format (list row) 'csv)))
  (nl-llm-cli-front--check
   "full benchmark SQL INSERT uses reference field order"
   (string-match-p
    "INSERT INTO llama_bench (build_commit, build_number, cpu_info, gpu_info"
    (nl-llm-cli-bench-format (list row) 'sql))))

(nl-llm-cli-front--check
 "llama-bench SQL schema matches reference"
 (with-temp-buffer
   (insert-file-contents
    (expand-file-name "fixtures/llama-bench-sql-header.txt"
                      nl-llm-cli-front--directory))
   (equal (buffer-string) (nl-llm-cli-bench-sql-header))))

(nl-llm-cli-front--check
 "llama-bench markdown header matches reference"
 (with-temp-buffer
   (insert-file-contents
    (expand-file-name "fixtures/llama-bench-md-header.txt"
                      nl-llm-cli-front--directory))
   (equal (buffer-string) (nl-llm-cli-bench-md-header))))

(nl-llm-cli-front--check
 "benchmark markdown CPU default field selection"
 (equal (nl-llm-cli-bench-md-fields nil "CPU")
        '("model" "size" "params" "backend" "n_threads" "test" "t/s")))
(nl-llm-cli-front--check
 "benchmark markdown GPU default field selection"
 (equal (nl-llm-cli-bench-md-fields nil "CUDA")
        '("model" "size" "params" "backend" "n_gpu_layers" "test" "t/s")))
(nl-llm-cli-front--check
 "benchmark markdown varied option field selection"
 (equal (nl-llm-cli-bench-md-fields
         '(:n-threads (4 8) :n-batch (1024 2048) :flash-attn ("on" "off"))
         "CUDA")
        '("model" "size" "params" "backend" "n_gpu_layers"
          "n_threads" "n_batch" "flash_attn" "test" "t/s")))
(let ((row '(:model "tiny" :model-type "tiny" :model-size 1048576
             :model-n-params 1000000 :backend "CUDA" :n-gpu-layers -1
             :n-prompt 8 :n-gen 0 :n-depth 0 :avg-ts 4.0 :stddev-ts 0.0)))
  (nl-llm-cli-front--check
   "benchmark markdown formatter uses reference field selection"
   (let ((text (nl-llm-cli-bench-format (list row) 'md nil "CUDA")))
     (and (string-match-p "ngl" (car (split-string text "\n")))
          (not (string-match-p "threads" (car (split-string text "\n"))))))))

(nl-llm-cli-front--check
 "benchmark markdown build footer follows reference"
 (equal (nl-llm-cli-bench-format
         '((:model "tiny" :build-commit "abc123" :build-number 7)) 'md)
        (concat "| model                          |\n"
                "| ------------------------------ |\n"
                "| tiny                           |\n"
                "\nbuild: abc123 (7)\n")))

(let ((row '(:model-type "qwen2 7B Q4_K - Medium"
             :model-size 4677120000 :model-n-params 7615616512
             :backend "CUDA" :n-prompt 128 :n-gen 0 :n-depth 2
             :avg-ts 120.346696 :stddev-ts 0.504647)))
  (nl-llm-cli-front--check "benchmark markdown model size follows reference"
                           (equal (nl-llm-cli--bench-md-value row "size" :model-size)
                                  "4.36 GiB"))
  (nl-llm-cli-front--check "benchmark markdown parameter count follows reference"
                           (equal (nl-llm-cli--bench-md-value row "params" :model-n-params)
                                  "7.62 B"))
  (nl-llm-cli-front--check "benchmark markdown test label follows reference"
                           (equal (nl-llm-cli--bench-md-value row "test" :test)
                                  "pp128 @ d2"))
  (nl-llm-cli-front--check "benchmark markdown throughput follows reference"
                           (equal (nl-llm-cli--bench-md-value row "t/s" :t/s)
                                  "120.35 ± 0.50"))
  (nl-llm-cli-front--check "benchmark markdown backend follows reference"
                           (equal (nl-llm-cli--bench-md-value row "backend" :backend)
                                  "CUDA")))

(nl-llm-cli-front--check
 "llama-bench SQL INSERT keeps reference quoting"
 (string-match-p
  "INSERT INTO llama_bench (model, tokens) VALUES ('tiny', '2');"
  (nl-llm-cli-bench-format '((:model "tiny" :tokens 2)) 'sql)))

(let* ((backend (nl-llm-cli-front--backend))
       (rows (nl-llm-cli-bench-run backend "prompt" '(:threads (1 2)) 2)))
  (nl-llm-cli-front--check "benchmark runs parameter matrix"
                           (and (= (length rows) 2)
                                (equal (plist-get (car rows) :model) "deterministic")
                                (= (plist-get (car rows) :iterations) 2)
                                (numberp (plist-get (car rows) :tokens-per-second)))))

(let* ((backend (nl-llm-cli-front--backend))
       (inputs (list "hello" "/exit"))
       (outputs nil)
       (session (nl-llm-cli-run
                 backend '(:single-turn t)
                 (lambda (_prompt) (prog1 (car inputs) (setq inputs (cdr inputs))))
                 (lambda (text) (push text outputs)))))
  (nl-llm-cli-front--check "single-turn loop exits after one answer"
                           (and (= (length (nl-llm-cli-session-messages session)) 2)
                                (= (length outputs) 1))))

(let* ((backend (nl-llm-cli-front--backend))
       (session (nl-llm-cli-session-new backend))
       output)
  (nl-llm-cli-session-turn session "again")
  (nl-llm-cli-front--check "regen replaces the previous assistant turn"
                           (and (nl-llm-cli--command session "/regen"
                                                   (lambda (text) (setq output text)))
                                (= (length (nl-llm-cli-session-messages session)) 2)
                                (equal (plist-get (cadr
                                                   (nl-llm-cli-session-messages session))
                                                  :content)
                                       "again")
                                (equal output "ready STOP"))))

(let* ((log-file (make-temp-file "nl-llm-cli-regen-log-"))
       (session (nl-llm-cli-session-new
                 (nl-llm-cli-front--backend) (list :session-log log-file)))
       (log-text nil))
  (unwind-protect
      (progn
        (nl-llm-cli-session-turn session "again")
        (nl-llm-cli--command session "/regen" #'ignore)
        (setq log-text (nl-llm-cli-front--read-file log-file))
        (nl-llm-cli-front--check "regen log omits duplicate user line"
                                 (and (= (with-temp-buffer
                                           (insert log-text)
                                           (how-many "^User:" (point-min) (point-max)))
                                         1)
                                      (= (with-temp-buffer
                                           (insert log-text)
                                           (how-many "^Assistant:" (point-min) (point-max)))
                                         2))))
    (delete-file log-file)))

(let* ((session (nl-llm-cli-session-new (nl-llm-cli-front--backend)
                                       '(:system-prompt "keep")))
       output)
  (setf (nl-llm-cli-session-pending-text session) "staged")
  (nl-llm-cli--command session "/clear now" (lambda (text) (setq output text)))
  (nl-llm-cli-front--check "clear removes staged text and keeps system prompt"
                           (and (null (nl-llm-cli-session-pending-text session))
                                (equal output "Chat history cleared.")
                                (= (length (nl-llm-cli-session-messages session)) 1)
                                (equal (plist-get
                                        (car (nl-llm-cli-session-messages session)) :role)
                                       "system"))))

(let ((session (nl-llm-cli-session-new
                (nl-llm-cli-front--backend) nil)))
  (nl-llm-cli-front--check "slash command dispatch follows reference set"
                           (and (eq (nl-llm-cli--command session "/exit now"
                                                         #'ignore)
                                    :quit)
                                (null (nl-llm-cli--command session "/quit"
                                                          #'ignore))
                                (null (nl-llm-cli--command session "/help"
                                                          #'ignore)))))

(let* ((backend (nl-llm-cli-front--backend))
       (inputs (list "/help" "/quit" "/exit"))
       (outputs nil)
       (session (nl-llm-cli-run
                 backend nil
                 (lambda (_prompt) (prog1 (car inputs) (setq inputs (cdr inputs))))
                 (lambda (text) (push text outputs))))
       (messages (nl-llm-cli-session-messages session)))
  (nl-llm-cli-front--check "help and quit text reach the backend as user turns"
                           (and (= (length outputs) 2)
                                (equal (plist-get (cadr messages) :content) "/quit")
                                (equal (plist-get (car (last messages)) :content)
                                       "/help"))))

(let* ((path (make-temp-file "nl-llm-cli-image-"))
       (log-file (make-temp-file "nl-llm-cli-media-log-"))
       (backend (nl-llm-cli-front--backend))
       observed encoded output media-log)
  (unwind-protect
      (progn
        (setq backend
              (plist-put backend :encode-image
                         (lambda (file)
                           (setq encoded file)
                           '(:fixture-image t))))
        (setq backend
              (plist-put backend :encode-audio
                         (lambda (_file) '(:fixture-audio t))))
        (setq backend
              (plist-put backend :encode-video
                         (lambda (_file) '(:fixture-video t))))
        (setq backend
              (plist-put backend :render
                         (lambda (messages)
                           (setq observed messages)
                           "rendered")))
        (let ((session (nl-llm-cli-session-new
                        backend (list :session-log log-file))))
          (nl-llm-cli--command session (concat "/image " path)
                               (lambda (text) (setq output text)))
          (nl-llm-cli--command session (concat "/audio " path) #'ignore)
          (nl-llm-cli--command session (concat "/video " path) #'ignore)
          (setq media-log (nl-llm-cli-front--read-file log-file))
          (nl-llm-cli-session-turn session "describe")
          (let ((user (car (last observed))))
            (nl-llm-cli-front--check "image command delegates to fake encoder hook"
                                     (and (equal encoded path)
                                          (equal output
                                                 (format "Loaded media from '%s'" path))
                                          (equal (plist-get user :content) "describe")
                                          (equal (plist-get (car (plist-get user :media))
                                                            :encoded)
                                                 '(:fixture-image t))
                                          (equal (mapcar (lambda (media)
                                                           (plist-get media :type))
                                                         (plist-get user :media))
                                                 '("image" "audio" "video"))
                                          (equal media-log
                                                 (concat "User: Added media: " path "\n"
                                                         "User: Added media: " path "\n"
                                                         "User: Added media: " path "\n"))
                                          (null (nl-llm-cli-session-pending-media
                                                 session)))))))
    (delete-file path)
    (delete-file log-file)))

(let ((output ""))
  (nl-llm-cli-front--check "tool dispatch help without a model"
                           (and (eq (nl-llm-cli-main nil '("--help")
                                                     (lambda (text) (setq output text)))
                                    :help)
                                (equal output (nl-llm-args-help)))))

(let ((output ""))
  (nl-llm-cli-front--check "bash completion dispatch without a model"
                           (and (eq (nl-llm-cli-main nil '("--completion-bash")
                                                     (lambda (text) (setq output text)))
                                    :completion-bash)
                                (equal output (nl-llm-args-bash-completion)))))

(let* ((backend (nl-llm-cli-front--backend))
       (output nil)
       (session (nl-llm-cli-main
                 backend '("--prompt" "hello" "--system-prompt" "rules")
                 (lambda (text) (push text output))))
       (messages (nl-llm-cli-session-messages session)))
  (nl-llm-cli-front--check "CLI prompt and system prompt are single turn"
                           (and (= (length messages) 3)
                                (equal (plist-get (car (last messages 2)) :content)
                                       "hello")
                                (= (length output) 1))))

(let* ((backend (nl-llm-cli-front--backend))
       (prompt-file (make-temp-file "nl-llm-cli-main-prompt-"))
       (session nil))
  (unwind-protect
      (progn
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region "from file\n\n" nil prompt-file nil 'silent))
        (setq session (nl-llm-cli-main backend (list "--file" prompt-file)
                                       (lambda (_text) nil)))
        (nl-llm-cli-front--check "CLI prompt file starts one turn"
                                 (and (= (length (nl-llm-cli-session-messages session)) 2)
                                      (equal (plist-get (cadr
                                                         (nl-llm-cli-session-messages
                                                          session))
                                                        :content)
                                             "from file\n")))
        (delete-file prompt-file))))

(let* ((backend (nl-llm-cli-front--backend))
       (system-file (make-temp-file "nl-llm-cli-main-system-"))
       (session nil)
       (rendered nil))
  (unwind-protect
      (progn
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region "system file\n" nil system-file nil 'silent))
        (setq session
              (nl-llm-cli-main backend
                              (list "--system-prompt-file" system-file
                                    "--prompt" "hello")
                              (lambda (_text) nil))
              rendered (funcall (plist-get backend :last-messages)))
        (nl-llm-cli-front--check "CLI system prompt file loads its content"
                                 (and (equal (plist-get (car rendered) :role)
                                             "system")
                                      (equal (plist-get (car rendered) :content)
                                             "system file")
                                      (= (length
                                          (nl-llm-cli-session-messages session))
                                         3)))
        (delete-file system-file))))

(let* ((backend (nl-llm-cli-front--backend))
       (_session (nl-llm-cli-main backend
                                 '("--prompt" "one\\ntwo\\x21")
                                 (lambda (_text) nil)))
       (messages (funcall (plist-get backend :last-messages))))
  (nl-llm-cli-front--check "CLI prompt escapes match common.cpp"
                           (equal (plist-get (car messages) :content)
                                  "one\ntwo!")))

(let* ((backend (nl-llm-cli-front--backend))
       (_session (nl-llm-cli-main backend
                                 '("--prompt" "one\\ntwo\\x21" "--no-escape")
                                 (lambda (_text) nil)))
       (messages (funcall (plist-get backend :last-messages))))
  (nl-llm-cli-front--check "CLI no-escape preserves prompt bytes"
                           (equal (plist-get (car messages) :content)
                                  "one\\ntwo\\x21")))

(let* ((backend (nl-llm-cli-front--backend))
       (session (nl-llm-cli-main backend
                                 '("--prompt" "hello"
                                   "--reverse-prompt" "ready"
                                   "--reverse-prompt" "S\\x54OP")
                                 (lambda (_text) nil))))
  (nl-llm-cli-front--check "CLI reverse prompt maps and unescapes antiprompt"
                           (and (equal (plist-get
                                        (nl-llm-cli-session-last-generation session)
                                        :stop-reason)
                                       "reverse-prompt")
                                (equal (plist-get
                                        (car (funcall
                                              (plist-get backend :last-messages)))
                                        :role)
                                       "user")
                                (equal (plist-get
                                        (car (nl-llm-cli-session-messages session))
                                        :content)
                                       ""))))

(nl-llm-cli-front--check "CLI escape hex follows strtol byte value"
                         (= (aref (nl-llm-cli--process-escapes "\\x-1") 0)
                            255))

(let ((calls nil)
      (response '((choices . (((message . ((content . "ok")))
                               (finish_reason . "stop"))))
                  (usage . ((completion_tokens . 2)))
                  (timings . ((predicted_per_second . 2.5)
                              (predicted_ms . 800.0)))))
      result)
  (setq result
        (nl-llm-openai-benchmark
         "https://example.test/v1/" "test-model" '("one" "two") "secret"
         '(:max-tokens 7 :timeout 9 :temperature 0.2 :top-k 4 :top-p 0.9
           :min-p 0.01 :reasoning-effort "high")
         (lambda (url headers body timeout)
           (push (list url headers body timeout) calls)
           response)))
  (nl-llm-cli-front--check "OpenAI endpoint and request body"
                           (and (= (length calls) 2)
                                (equal (caar calls)
                                       "https://example.test/v1/chat/completions")
                                (string-match-p "test-model" (nth 2 (car calls)))
                                (string-match-p "n_predict" (nth 2 (car calls)))
                                (string-match-p "top_k" (nth 2 (car calls)))
                                (string-match-p "reasoning_effort" (nth 2 (car calls)))
                                (equal (cdr (assoc "Content-Type" (nth 1 (car calls))))
                                       "application/json")
                                (equal (cdr (assoc "Authorization" (nth 1 (car calls))))
                                       "Bearer secret")
                                (not (assoc "x-opencode-session" (nth 1 (car calls))))
                                (= (nth 3 (car calls)) 9)))
  (nl-llm-cli-front--check "OpenAI response benchmark summary"
                           (and (= (length (plist-get result :requests)) 2)
                                (equal (plist-get (car (plist-get result :requests)) :text)
                                       "ok")
                                (= (plist-get (car (plist-get result :requests))
                                              :generation-ms)
                                   800.0)
                                (equal (plist-get (car (plist-get result :requests))
                                                 :finish-reason)
                                       "stop")
                                (numberp (plist-get result :tokens-per-second)))))

(let ((process-environment (copy-sequence process-environment))
      env-headers explicit-headers)
  (setenv "LLAMA_API_KEY" "environment-secret")
  (nl-llm-openai-benchmark
   "https://example.test" "model" '("prompt") nil nil
   (lambda (_url headers _body _timeout)
     (setq env-headers headers)
     '((choices . (((message . ((content . "ok")))))))))
  (nl-llm-openai-benchmark
   "https://example.test" "model" '("prompt") "explicit-secret" nil
   (lambda (_url headers _body _timeout)
     (setq explicit-headers headers)
     '((choices . (((message . ((content . "ok")))))))))
  (nl-llm-cli-front--check
   "llama-eval API key environment fallback and override"
   (and (equal (cdr (assoc "Authorization" env-headers))
               "Bearer environment-secret")
        (equal (cdr (assoc "Authorization" explicit-headers))
               "Bearer explicit-secret"))))

(let ((statuses '(408 409 425 429 500))
      (response '((choices . (((message . ((content . "retry-ok"))))))))
      ok)
  (setq ok
        (dolist (status statuses t)
          (let ((calls 0) result)
            (setq result
                  (nl-llm-openai-benchmark
                   "https://example.test" "test-model" '("one") nil
                   '(:retries 2 :retry-delay 0)
                   (lambda (&rest _arguments)
                     (setq calls (1+ calls))
                     (if (= calls 1)
                         (signal 'nl-llm-openai-http-error (list status "temporary"))
                       response))))
            (unless (and (= calls 2)
                         (equal (plist-get
                                 (car (plist-get result :requests)) :text)
                                "retry-ok"))
              (setq ok nil)))))
  (nl-llm-cli-front--check "OpenAI benchmark retries server errors"
                           ok))

(let ((messages nil) (calls 0))
  (nl-llm-openai-benchmark
   "https://example.test" "model" '("prompt") nil
   (list :retries 1 :retry-delay 0
         :retry-writer (lambda (line) (push line messages)))
   (lambda (&rest _arguments)
     (setq calls (1+ calls))
     (if (= calls 1)
         (signal 'nl-llm-openai-http-error '(500 "temporary"))
       '((choices . (((message . ((content . "ok"))))))))))
  (nl-llm-cli-front--check
   "llama-eval retry progress line"
   (equal (nreverse messages)
          '("  [https://example.test/v1/chat/completions] HTTP 500: temporary; retry 1/1 in 0s"))))

(let (headers)
  (nl-llm-openai-benchmark
   "https://opencode.example/v1" "model" '("one") nil
   '(:session-id "task-17" :retries 0 :retry-delay 0)
   (lambda (_url request-headers _body _timeout)
     (setq headers request-headers)
     '((choices . (((message . ((content . "ok")))))))))
  (nl-llm-cli-front--check "OpenCode session header follows reference host rule"
                           (equal (cdr (assoc "x-opencode-session" headers))
                                  "task-17")))

(let (headers)
  (nl-llm-openai-benchmark
   "https://opencode.example/v1" "model" '("first" "second") nil
   '(:session-ids ("task-a-unique" "task-b-unique")
     :retries 0 :retry-delay 0)
   (lambda (_url request-headers _body _timeout)
     (push (cdr (assoc "x-opencode-session" request-headers)) headers)
     '((choices . (((message . ((content . "ok")))))))))
  (nl-llm-cli-front--check "OpenCode routes one session per prompt"
                           (equal (nreverse headers)
                                  '("task-a-unique" "task-b-unique"))))

(let (headers)
  (nl-llm-openai-benchmark
   "https://opencode.example/v1" "model" '("first" "second") nil
   '(:task-ids ("eval_000_001" "eval_000_002") :retries 0 :retry-delay 0)
   (lambda (_url request-headers _body _timeout)
     (push (cdr (assoc "x-opencode-session" request-headers)) headers)
     '((choices . (((message . ((content . "ok")))))))))
  (setq headers (nreverse headers))
  (nl-llm-cli-front--check
   "OpenCode generates unique task session ids"
   (and (= (length headers) 2)
        (string-match-p
         "^eval_000_001-[0-9a-f]\\{12\\}4[0-9a-f]\\{3\\}[89ab][0-9a-f]\\{15\\}$"
         (car headers))
        (string-match-p
         "^eval_000_002-[0-9a-f]\\{12\\}4[0-9a-f]\\{3\\}[89ab][0-9a-f]\\{15\\}$"
         (cadr headers))
        (not (equal (car headers) (cadr headers))))))

(let ((calls 0) failed)
  (setq failed
        (condition-case nil
            (progn
              (nl-llm-openai-benchmark
               "https://example.test" "test-model" '("one") nil
               '(:retries 5 :retry-delay 0)
               (lambda (&rest _arguments)
                 (setq calls (1+ calls))
                 (signal 'nl-llm-openai-http-error '(400 "bad request"))))
              nil)
          (user-error t)))
  (nl-llm-cli-front--check "OpenAI benchmark stops on client errors"
                           (and failed (= calls 1))))

(let ((calls 0)
      (reply '((choices . (((message . ((content . "recovered"))))))))
      result)
  (setq result
        (nl-llm-openai-benchmark
         "https://example.test" "test-model" '("one") nil
         '(:retries 1 :retry-delay 0)
         (lambda (&rest _arguments)
           (setq calls (1+ calls))
           (if (= calls 1) '((choices . nil)) reply))))
  (nl-llm-cli-front--check "OpenAI benchmark retries empty replies"
                           (and (= calls 2)
                                (equal (plist-get
                                        (car (plist-get result :requests)) :text)
                                       "recovered"))))

(let ((cases
       (list
        (cons "reply is not a JSON object" [((choices . nil))])
        (cons "reply has no choices" (make-hash-table :test 'eq))
        (cons "reply has no message"
              (list (cons 'choices (list (list (cons 'index 0))))))
        (cons "reply is empty"
              (list (cons 'choices
                          (list (list (cons 'message
                                            (list (cons 'content ""))))))))
        (cons nil
              (list (cons 'choices
                          (list (list (cons 'message
                                            (list (cons 'content "ok"))))))))))
      okay)
  (setq okay
        (dolist (case cases t)
          (unless (equal (nl-llm-openai--null-reply-reason (cdr case)) (car case))
            (setq okay nil))))
  (nl-llm-cli-front--check "llama-eval null reply reasons" okay))

(let (written captured-parameters)
  (let ((backend
         (list :tokenize (lambda (text) (string-to-list text))
               :detokenize (lambda (ids) (apply #'string ids))
               :generate (lambda (_ids parameters callback)
                           (setq captured-parameters parameters)
                           (funcall callback ?o)
                           (funcall callback ?k)
                           '(:stop-reason "eos")))))
    (nl-llm-cli-front--check
     "completion help matches reference fixture"
     (eq (nl-llm-completion-main nil '("--help")
                                 (lambda (text) (setq written text))) :help))
    (nl-llm-cli-front--check "completion help exact bytes"
                             (equal written nl-llm-args--completion-help))
    (setq written nil)
    (nl-llm-cli-front--check
     "completion version matches reference"
     (eq (nl-llm-completion-main nil '("--version")
                                 (lambda (text) (setq written text))) :version))
    (nl-llm-cli-front--check "completion version exact bytes"
                             (equal written nl-llm-args--completion-version))
    (setq written nil)
    (nl-llm-completion-main nil '("--completion-bash")
                            (lambda (text) (setq written text)))
    (nl-llm-cli-front--check "completion bash exact fixture"
                             (equal written nl-llm-args--completion-script))
    (setq written nil)
    (let ((result (nl-llm-completion-main
                   backend '("--prompt" "hi" "-no-cnv")
                   (lambda (text) (setq written text)))))
      (nl-llm-cli-front--check "completion writes generated text"
                               (and (equal written "ok")
                                    (equal (plist-get result :text) "ok")))
      (nl-llm-cli-front--check "completion forwards conversation mode"
                               (equal (plist-get captured-parameters
                                                :conversation-mode)
                                      nil)))))

(let* ((cli (cdr (assoc "llama-cli" nl-llm-args-program-option-names)))
       (completion (cdr (assoc "llama-completion"
                               nl-llm-args-program-option-names)))
       (exclusive (cl-find-if (lambda (name) (not (member name completion))) cli))
       (rejected (and exclusive
                      (condition-case err
                          (progn (nl-llm-args-parse (list exclusive)
                                                    "llama-completion")
                                 nil)
                        (user-error (string-prefix-p "error: invalid argument:"
                                                      (error-message-string err)))))))
  (nl-llm-cli-front--check "completion rejects options absent from reference inventory"
                           rejected))

(let* ((backend (nl-llm-cli-front--backend))
       (written "")
       (result (nl-llm-completion-main
                backend (list "-m" "probe.gguf" "--conversation"
                              "--system-prompt" "system rule"
                              "--prompt" "question")
                (lambda (text) (setq written (concat written text)))))
       (messages (funcall (plist-get backend :last-messages))))
  (nl-llm-cli-front--check
   "completion renders system and user conversation"
   (and result
        (equal written "ready<think>secret</think> STOP")
        (equal (mapcar (lambda (message)
                         (list (plist-get message :role)
                               (plist-get message :content)))
                       messages)
               '(("system" "system rule") ("user" "question"))))))

(let* ((directory (file-name-as-directory (make-temp-file "nl-llm-cli-glob-cap-" t)))
       (session (nl-llm-cli-session-new (nl-llm-cli-front--backend)))
       messages)
  (unwind-protect
      (let ((default-directory directory))
        (dotimes (index 101)
          (write-region "x" nil (expand-file-name (format "f%03d.txt" index)
                                                   directory) nil 'silent))
        (nl-llm-cli--command session "/glob *.txt"
                             (lambda (text) (push text messages)))
        (let ((staged (nl-llm-cli-session-pending-text session)) (count 0) (start 0))
          (while (string-match "--- File:" staged start)
            (setq count (1+ count) start (match-end 0)))
          (nl-llm-cli-front--check "glob cap stages 100 files and exact warning"
                                   (and (= count 100) (= (length messages) 101)
                                        (equal (car messages)
                                               "Maximum number of globbed files allowed (100) reached.")))))
    (delete-directory directory t)))

(let* ((summary
        (nl-llm-cli-multiple-choice-report
         '((:correct t :scores (a b c d))
           (:correct nil :scores (a b c d))
           (:correct t :scores (a b)))))
       (single
        (nl-llm-cli-multiple-choice-report
         '((:correct t :scores (a b c d))))))
  (nl-llm-cli-front--check
   "multiple-choice cumulative and final reference lines"
   (and (equal (mapconcat #'identity (plist-get summary :progress) "")
               "1\t100.00000000\n2\t50.00000000\n3\t66.66666667\n")
        (equal (plist-get summary :final-result)
               "Final result: 66.6667 +/- 33.3333\n")
        (equal (plist-get summary :random-chance)
               "Random chance: 30.0000 +/- 32.4037\n")
        (equal (plist-get single :final-result)
               "Final result: 100.0000 +/- nan\n"))))

(nl-llm-cli-front--check
 "HellaSwag cumulative Wilson output lines"
 (equal
  (mapconcat #'identity
             (plist-get
              (nl-llm-cli-hellaswag-report
               '((:correct t) (:correct nil) (:correct t)))
              :lines) "")
  (concat "1\t100.00000000%\t[20.6549%, 100.0000%]\n"
          "2\t50.00000000%\t[9.4531%, 90.5469%]\n"
          "3\t66.66666667%\t[20.7660%, 93.8508%]\n")))

(let* ((task (lambda (first second answer)
               (list :scores (list (list :selection-score first)
                                   (list :selection-score second))
                     :answer answer :correct (> first second))))
       (summary (nl-llm-cli-winogrande-report
                 (list (funcall task 0.125 0.0 1)
                       (funcall task -1.0 -0.5 1)
                       (funcall task -0.125 -0.25 1))))
       (large (nl-llm-cli-winogrande-report
               (make-list 100 (funcall task 1.0 0.0 1)))))
  (nl-llm-cli-front--check
   "WinoGrande cumulative rows and 100-task final threshold"
   (and (equal (mapconcat #'identity (plist-get summary :lines) "")
               (concat "1\t100.0000\t  0.125000    0.000000  1  1\n"
                       "2\t50.0000\t -1.000000   -0.500000  2  1\n"
                       "3\t66.6667\t -0.125000   -0.250000  1  1\n"))
        (not (plist-member summary :final-result))
        (equal (plist-get large :final-result)
               "Final Winogrande score(100 tasks): 100.0000 +/- 0.0000\n"))))

(let* ((parameters '(:n-pp (1) :n-tg (1) :n-pl (1) :n-kv-max 8
                    :is-pp-shared nil :kv-unified nil :n-batch 16
                    :n-ubatch 8 :flash-attn 0 :n-gpu-layers 0
                    :n-threads 1 :n-threads-batch 1))
       (row (car (nl-llm-cli-batched-bench-plan parameters)))
       (calls nil)
       (backend (list :generate-batch
                      (lambda (received-parameters received-row)
                        (push (list received-parameters received-row) calls)
                        '(:t-pp-us 250000 :t-tg-us 500000))))
       (actual (nl-llm-cli-batched-bench-run backend parameters))
       (expected (concat (nl-llm-cli-batched-bench-md-header)
                         (nl-llm-cli-batched-bench-format-row
                          parameters row 250000 500000 'md))))
  (nl-llm-cli-front--check
   "batched bench calls fake batch backend"
   (and (equal actual expected)
        (= (length calls) 1)
        (equal (cadar calls) row)
        (equal (caar calls) parameters)))
  (nl-llm-cli-front--check
   "batched bench emits JSONL and rejects missing hook"
   (and (string-prefix-p "{" (nl-llm-cli-batched-bench-run backend parameters 'jsonl))
        (condition-case err
            (progn (nl-llm-cli-batched-bench-run nil parameters) nil)
          (error (string-match-p ":generate-batch" (error-message-string err)))))))

(let ((state (nl-llm-cli-eval-state-new "humaneval"))
      (task '(:task_id "case-7" :expected "{\"task_id\":\"HumanEval/7\"}"
              :answer "function" :question_text "  \nImplement the task"
              :grader_log (:reason "wrong output") :correct nil :status "ok"
              :tokens 12 :tps_gen 4.25 :t_gen_ms 750.0 :server_name "fake")))
  (setf (nl-llm-cli-eval-state-processed state) 2)
  (nl-llm-cli-front--check
   "llama-eval progress uses code-suite task id and formatted result row"
   (let ((line (nl-llm-cli-eval-state-progress state task 8 1)))
     (and (string-match-p "HUMANEVAL   Implement the task" line)
          (string-match-p "HumanEval/7" line)
          (string-match-p "wrong output" line)
          (string-match-p "4.2    0.8" line)
          (string-match-p "0.500]  fake" line)))))

(let ((state (nl-llm-cli-eval-state-new "fixture")))
  (setf (nl-llm-cli-eval-state-all-tasks state)
        '((0 . "fixture_000_000") (1 . "fixture_000_001")))
  (puthash "fixture_000_000" '(:status "ok") (nl-llm-cli-eval-state-cases state))
  (nl-llm-cli-front--check
   "eval resume leaves pending tasks in original order"
   (and (not (nl-llm-cli-eval-state-complete-p state))
        (equal (nl-llm-cli-eval-state-pending-tasks state)
               '((1 . "fixture_000_001")))))
  (puthash "fixture_000_001" '(:status "ok") (nl-llm-cli-eval-state-cases state))
  (nl-llm-cli-front--check
   "eval resume completes only after all tasks have ok rows"
   (and (nl-llm-cli-eval-state-complete-p state)
        (null (nl-llm-cli-eval-state-pending-tasks state)))))

(let* ((question (list :text "Q" :prompt "P" :answer "A"))
       (dataset (list :get-question (lambda (index) (and (= index 4) question))
                      :get-question-text (lambda (value) (plist-get value :text))
                      :get-prompt (lambda (value) (plist-get value :prompt))
                      :get-answer (lambda (value) (plist-get value :answer))))
       (state (nl-llm-cli-eval-state-new "fixture" nil nil dataset)))
  (nl-llm-cli-front--check
   "eval get-case uses fake dataset question prompt and answer hooks"
   (equal (nl-llm-cli-eval-state-get-case state 4) '("Q" "P" "A")))
  (nl-llm-cli-front--check
   "eval get-case reports missing dataset"
   (condition-case err
       (progn (nl-llm-cli-eval-state-get-case (nl-llm-cli-eval-state-new "fixture") 0) nil)
     (error (equal (error-message-string err) "Dataset not loaded.")))))

(let* ((question (list :text "question" :prompt "prompt" :answer "gold"))
       (dataset (list :get-question (lambda (_index) question)
                      :get-question-text (lambda (value) (plist-get value :text))
                      :get-prompt (lambda (value) (plist-get value :prompt))
                      :get-answer (lambda (value) (plist-get value :answer))))
       (state (nl-llm-cli-eval-state-new "fixture" '(:temperature 0.5) "model" dataset)))
  (setf (nl-llm-cli-eval-state-tasks state)
        '((0 . "fixture_000_000") (1 . "fixture_000_001"))
        (nl-llm-cli-eval-state-all-tasks state)
        '((0 . "fixture_000_000") (1 . "fixture_000_001"))
        (nl-llm-cli-eval-state-total state) 2
        (nl-llm-cli-eval-state-total-time state) 1.25)
  (nl-llm-cli-eval-state-add-result
   state "fixture_000_000" "prompt" "gold" "gold" "gold" nil t "ok" 4 2.0 500)
  (let* ((dump (nl-llm-cli-eval-state-dump-data state))
         (task-states (plist-get dump :task_states))
         (cases (plist-get task-states :cases))
         (pending (gethash "fixture_000_001" cases)))
    (nl-llm-cli-front--check
     "eval dump-data preserves completed rows and materializes pending cases"
     (and (equal (plist-get dump :tasks) ["fixture_000_000" "fixture_000_001"])
          (= (plist-get task-states :correct) 1)
          (= (plist-get task-states :total) 2)
          (equal (plist-get pending :prompt) "prompt")
          (equal (plist-get pending :expected) "gold")
          (= (plist-get pending :problem_idx) 1)
          (equal (plist-get pending :status) "pending")))))

(when (> nl-llm-cli-front--failures 0) (kill-emacs 1))
(princ (format "checks=72 failures=%d\n" nl-llm-cli-front--failures))

;;; cli-front-test.el --- deterministic chat and completion backend tests -*- lexical-binding: t; -*-

(require 'cl-lib)
(require 'subr-x)
(load (expand-file-name "../lisp/nl-llm-cli.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)

(defvar nl-llm-cli-front--failures 0)

(defun nl-llm-cli-front--check (name value)
  (princ (format "%-36s %s\n" name (if value "PASS" "FAIL")))
  (unless value (setq nl-llm-cli-front--failures
                      (1+ nl-llm-cli-front--failures))))

(defun nl-llm-cli-front--read-file (path)
  "Read the test file at PATH."
  (with-temp-buffer (insert-file-contents path) (buffer-string)))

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
                                (equal (plist-get (cadr history) :content) "hello")
                                (= (length history) 3)))
  (nl-llm-cli-front--check "generation result retained"
                           (equal (plist-get (nl-llm-cli-session-last-generation session)
                                             :stop-reason)
                                  "eos"))
  (nl-llm-cli-front--check "system prompt rendered first"
                           (and (equal (plist-get (car rendered-history) :role) "system")
                                (equal (plist-get (cadr rendered-history) :content)
                                       "hello"))))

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
       (session (nl-llm-cli-session-new backend '(:show-reasoning t :color t :isatty t)))
       (shown (nl-llm-cli--display-text session "<think>secret</think>answer")))
  (nl-llm-cli-front--check "reasoning visible and color on a tty"
                           (and (string-match-p "secret" shown)
                                (string-prefix-p "\e[32m" shown))))

(let* ((backend (nl-llm-cli-front--backend))
       (prompt-file (make-temp-file "nl-llm-cli-prompt-"))
       (log-file (make-temp-file "nl-llm-cli-session-"))
       session log-text)
  (unwind-protect
      (progn
        (let ((coding-system-for-write 'utf-8-unix))
          (write-region "file prompt" nil prompt-file nil 'silent))
        (setq session (nl-llm-cli-session-new
                       backend (list :prompt-file prompt-file :session-log log-file)))
        (nl-llm-cli-session-turn session "")
        (setq log-text (nl-llm-cli-front--read-file log-file))
        (nl-llm-cli-front--check "prompt file and session log"
                                 (and (equal (plist-get
                                              (car (funcall (plist-get backend
                                                                       :last-messages)))
                                              :content)
                                             "file prompt")
                                      (string-match-p "user:\nfile prompt" log-text)
                                      (string-match-p "assistant:\nready" log-text))))
    (delete-file prompt-file)
    (delete-file log-file)))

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

(when (> nl-llm-cli-front--failures 0) (kill-emacs 1))
(princ (format "checks=12 failures=%d\n" nl-llm-cli-front--failures))

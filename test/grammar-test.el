;;; grammar-test.el --- first grammar matcher case -*- lexical-binding: t; -*-

(require 'nl-llm-grammar)

(defun nl-llm-grammar-test--check (name condition)
  (unless condition (error "Grammar test failed: %s" name)))

(let* ((grammar (nl-llm-grammar-parse "root ::= \"a\"\n"))
       (initial (nl-llm-grammar-start grammar))
       (allowed (nl-llm-grammar-allowed initial
                                        (vector (string-make-unibyte "a")
                                                (string-make-unibyte "b"))))
       (after (nl-llm-grammar-accept initial (string-make-unibyte "a"))))
  (nl-llm-grammar-test--check "literal a is the only initial candidate"
                              (and (aref allowed 0) (not (aref allowed 1))))
  (nl-llm-grammar-test--check "initial state is not done"
                              (not (nl-llm-grammar-done-p initial)))
  (nl-llm-grammar-test--check "accepted literal completes state"
                              (nl-llm-grammar-done-p after))
  (nl-llm-grammar-test--check "piece overrun is rejected"
                              (condition-case nil
                                  (progn (nl-llm-grammar-accept after
                                                              (string-make-unibyte "a"))
                                         nil)
                                (error t))))


(let* ((grammar (nl-llm-grammar-parse "root ::= \"\\u65E5\\n\"\n"))
       (initial (nl-llm-grammar-start grammar))
       (encoded (encode-coding-string "日" 'utf-8 t))
       (first-byte (substring encoded 0 1))
       (tail (concat (substring encoded 1) (encode-coding-string "\n" 'utf-8 t)))
       (partial (nl-llm-grammar-accept initial first-byte))
       (complete (nl-llm-grammar-accept partial tail)))
  (nl-llm-grammar-test--check "UTF-8 partial byte remains viable"
                              (not (nl-llm-grammar-done-p partial)))
  (nl-llm-grammar-test--check "escaped Unicode literal completes"
                              (nl-llm-grammar-done-p complete))
  (nl-llm-grammar-test--check "invalid UTF-8 is rejected"
                              (condition-case nil
                                  (progn (nl-llm-grammar-accept
                                          initial (unibyte-string #xff)) nil)
                                (error t))))

(load-file "test/fixtures/grammar-mask-reference-fixture.el")
(dolist (row nl-llm-grammar-mask-reference-fixture)
  (let* ((source (if (equal (car row) "negative-class-overlap")
                     "root ::= [^é]\n" "root ::= [é]\n"))
         (grammar (nl-llm-grammar-parse source))
         (state (nl-llm-grammar-start grammar))
         (partial (substring (encode-coding-string "é" 'utf-8 t) 0 1))
         (allowed (nl-llm-grammar-allowed state (vector partial))))
    (nl-llm-grammar-test--check
     (format "reference partial UTF-8 mask %s" (car row))
     (= (if (aref allowed 0) 1 0) (cadr row)))))

(let* ((grammar (nl-llm-grammar-parse
                 "root ::= [a-c]+ \"!\" | \"x\"\n"))
       (initial (nl-llm-grammar-start grammar))
       (allowed (nl-llm-grammar-allowed
                 initial (vector (string-make-unibyte "b")
                                 (string-make-unibyte "x")
                                 (string-make-unibyte "z"))))
       (one (nl-llm-grammar-accept initial (string-make-unibyte "b")))
       (done (nl-llm-grammar-accept
              (nl-llm-grammar-accept one (string-make-unibyte "!"))
              (string-make-unibyte ""))))
  (nl-llm-grammar-test--check "class and alternative first bytes"
                              (and (aref allowed 0) (aref allowed 1)
                                   (not (aref allowed 2))))
  (nl-llm-grammar-test--check "repeated class then literal completes"
                              (nl-llm-grammar-done-p
                               (nl-llm-grammar-accept one
                                                     (string-make-unibyte "!")))))

(let* ((grammar (nl-llm-grammar-parse
                 "root ::= word \"!\"\nword ::= [a-z]+\n"))
       (initial (nl-llm-grammar-start grammar))
       (word (nl-llm-grammar-accept initial (string-make-unibyte "abc")))
       (done (nl-llm-grammar-accept word (string-make-unibyte "!"))))
  (nl-llm-grammar-test--check "forward rule reference and plus repetition"
                              (nl-llm-grammar-done-p done)))

(let ((failed nil))
  (condition-case nil
      (nl-llm-grammar-parse "root ::= root \"x\"\n")
    (error (setq failed t)))
  (nl-llm-grammar-test--check "left recursion is rejected" failed))

(load-file "test/fixtures/grammar-lazy-reference-fixture.el")
(let ((count 0))
  (dolist (row nl-llm-grammar-lazy-reference-fixture)
    (let* ((state (nl-llm-grammar--make-lazy-state
                   :patterns (list (nth 0 row))
                   :buffer (encode-coding-string (nth 1 row) 'utf-8 t)))
           (position (nl-llm-grammar--lazy-trigger-start state))
           (actual (or position -1)))
      (nl-llm-grammar-test--check
       (format "reference lazy pattern %d" count) (= actual (nth 2 row)))
      (setq count (1+ count))))
  (nl-llm-grammar-test--check "reference lazy pattern fixture count" (= count 7)))

(let* ((grammar (nl-llm-grammar-parse "root ::= <[3,5-7]>\n"))
       (initial (nl-llm-grammar-start grammar))
       (tokens (vector (cons 2 (string-make-unibyte "x"))
                       (cons 3 (string-make-unibyte ""))
                       (cons 6 (string-make-unibyte "z"))))
       (allowed (nl-llm-grammar-allowed-tokens initial tokens))
       (accepted (nl-llm-grammar-accept-token initial 6
                                               (string-make-unibyte "z"))))
  (nl-llm-grammar-test--check "token IDs are masked by token ranges"
                              (and (not (aref allowed 0)) (aref allowed 1)
                                   (aref allowed 2)))
  (nl-llm-grammar-test--check "reference token terminal consumes its ID"
                              (= (if (nl-llm-grammar-done-p accepted) 1 0)
                                 (cadr (assoc "token"
                                              nl-llm-grammar-lazy-token-reference-fixture)))))

(let* ((grammar (nl-llm-grammar-parse "root ::= \"OK\"\n"))
       (lazy (nl-llm-grammar-lazy-start grammar '("OK") nil nil))
       (all-allowed (nl-llm-grammar-lazy-allowed
                     lazy (vector (cons 1 (string-make-unibyte "x")))))
       (waiting (nl-llm-grammar-lazy-accept
                 lazy 1 (string-make-unibyte "prefix ")))
       (active (nl-llm-grammar-lazy-accept
                waiting 2 (string-make-unibyte "OK"))))
  (nl-llm-grammar-test--check "lazy matcher allows candidates before trigger"
                              (aref all-allowed 0))
  (nl-llm-grammar-test--check "lazy word trigger replays trigger bytes"
                              (and (not (nl-llm-grammar-lazy-active-p waiting))
                                   (nl-llm-grammar-lazy-active-p active)
                                   (nl-llm-grammar-done-p
                                    (nl-llm-grammar--lazy-state-state active)))))

(let* ((grammar (nl-llm-grammar-parse "root ::= \"open\"\n"))
       (lazy (nl-llm-grammar-lazy-start grammar nil '("tool:([a-z]+)") nil))
       (before (nl-llm-grammar-lazy-accept
                lazy 3 (string-make-unibyte "call tool:")))
       (after (nl-llm-grammar-lazy-accept
               before 4 (string-make-unibyte "open"))))
  (nl-llm-grammar-test--check "lazy regexp capture starts constrained text"
                              (and (nl-llm-grammar-lazy-active-p after)
                                   (nl-llm-grammar-done-p
                                    (nl-llm-grammar--lazy-state-state after)))))

(let* ((grammar (nl-llm-grammar-parse "root ::= \"日\"\n"))
       (lazy (nl-llm-grammar-lazy-start grammar '("日") nil nil))
       (after (nl-llm-grammar-lazy-accept
               lazy 5 (encode-coding-string "prefix 日" 'utf-8 t)))
       (reference-start (caddr (assoc "日" nl-llm-grammar-lazy-reference-fixture))))
  (nl-llm-grammar-test--check "UTF-8 lazy word trigger uses reference byte offset"
                              (and (= reference-start 7)
                                   (nl-llm-grammar-lazy-active-p after)
                                   (nl-llm-grammar-done-p
                                    (nl-llm-grammar--lazy-state-state after)))))

(let* ((grammar (nl-llm-grammar-parse "root ::= <[42]>\n"))
       (lazy (nl-llm-grammar-lazy-start grammar nil nil '(42)))
       (active (nl-llm-grammar-lazy-accept
                lazy 42 (string-make-unibyte "x"))))
  (nl-llm-grammar-test--check "lazy token trigger is included in grammar"
                              (and (nl-llm-grammar-lazy-active-p active)
                                   (nl-llm-grammar-done-p
                                    (nl-llm-grammar--lazy-state-state active)))))

(let* ((grammar (nl-llm-grammar-parse "root ::= \"日\"\n"))
       (state (nl-llm-grammar-start grammar))
       (first (nl-llm-grammar-accept-token state 7 (unibyte-string #xe6)))
       (second (nl-llm-grammar-accept-token first 8 (unibyte-string #x97)))
       (third (nl-llm-grammar-accept-token second 9 (unibyte-string #xa5))))
  (nl-llm-grammar-test--check "reference token pieces complete partial UTF-8"
                              (= (if (nl-llm-grammar-done-p third) 1 0)
                                 (cadr (assoc "utf8"
                                              nl-llm-grammar-lazy-token-reference-fixture)))))

(let* ((grammar (nl-llm-grammar-parse
                 "root ::= \"p\"\nunused ::= <[42]>\n"))
       (state (nl-llm-grammar-start grammar))
       (reference-accepted
        (cadr (assoc "opaque" nl-llm-grammar-lazy-token-reference-fixture)))
       (accepted
        (condition-case nil
            (progn (nl-llm-grammar-accept-token
                    state 42 (string-make-unibyte "p")) 1)
          (error 0))))
  (nl-llm-grammar-test--check "reference opaque token blocks character fallback"
                              (= accepted reference-accepted)))

(let* ((grammar (nl-llm-grammar-parse
                 "root ::= \"a\"? \"b\"{2,3} .\n"))
       (empty (nl-llm-grammar-start grammar))
       (after-bb (nl-llm-grammar-accept empty
                                         (string-make-unibyte "bb"))))
  (nl-llm-grammar-test--check "optional and bounded repetitions"
                              (nl-llm-grammar-done-p
                               (nl-llm-grammar-accept
                                after-bb (string-make-unibyte "x"))))
  (nl-llm-grammar-test--check "optional branch permits omission"
                              (nl-llm-grammar-done-p
                               (nl-llm-grammar-accept
                                (nl-llm-grammar-accept
                                 (nl-llm-grammar-accept empty
                                                       (string-make-unibyte "a"))
                                 (string-make-unibyte "bb"))
                                (string-make-unibyte "y")))))

(let ((grammar (nl-llm-grammar-parse
                "root ::= [^1-3]\n"))
      (empty (nl-llm-grammar-parse "root ::= \"\"\n")))
  (nl-llm-grammar-test--check "inverted class accepts outside range"
                              (nl-llm-grammar-done-p
                               (nl-llm-grammar-accept
                                (nl-llm-grammar-start grammar)
                                (string-make-unibyte "4"))))
  (nl-llm-grammar-test--check "empty literal rule is nullable"
                              (nl-llm-grammar-done-p (nl-llm-grammar-start empty))))


(load-file "test/fixtures/grammar-reference-fixture.el")
(let ((count 0) (random-count 0))
  (dolist (row nl-llm-grammar-reference-fixture)
    (let* ((case-id (nth 0 row))
           (grammar-text (nth 2 row))
           (candidate (nth 3 row))
           (expected-parse (= (nth 4 row) 1))
           (expected-accept (= (nth 5 row) 1))
           (expected-done (= (nth 6 row) 1))
           (grammar nil) (actual-parse nil) (actual-accept nil) (actual-done nil))
      (condition-case nil
          (progn
            (setq grammar (nl-llm-grammar-parse grammar-text)
                  actual-parse t)
            (let* ((state (nl-llm-grammar-start grammar))
                   (after (condition-case nil
                              (nl-llm-grammar-accept
                               state (encode-coding-string candidate 'utf-8 t))
                            (error nil))))
              (when after
                (setq actual-accept t
                      actual-done (and (nl-llm-grammar-done-p after) t)))))
        (error nil))
      (unless (and (eq actual-parse expected-parse)
                   (eq actual-accept expected-accept)
                   (eq actual-done expected-done))
        (error "Reference mismatch %s: got %S/%S/%S expected %S/%S/%S"
               case-id actual-parse actual-accept actual-done
               expected-parse expected-accept expected-done))
      (setq count (1+ count))
      (when (string-prefix-p "R" case-id)
        (setq random-count (1+ random-count)))))
  (unless (= count (length nl-llm-grammar-reference-fixture))
    (error "Reference fixture row count mismatch"))
  (princ (format "reference fixture passed: %d cases; random seed 73191: %d cases\n"
                 count random-count)))

(princ "grammar parser and matcher tests passed\n")
;;; grammar-test.el ends here

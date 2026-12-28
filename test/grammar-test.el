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

(princ "grammar literal and core tests passed\n")
;;; grammar-test.el ends here

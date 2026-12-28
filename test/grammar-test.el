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

(princ "grammar literal tests passed\n")
;;; grammar-test.el ends here

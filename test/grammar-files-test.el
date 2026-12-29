;;; grammar-files-test.el --- reference grammar file coverage -*- lexical-binding: t; -*-

(require 'nl-llm-grammar)
(load-file "test/fixtures/grammar-files-reference-fixture.el")

(dolist (row nl-llm-grammar-files-reference-fixture)
  (let ((success t))
    (condition-case nil
        (nl-llm-grammar-parse (nth 1 row))
      (error (setq success nil)))
    (unless (eq success (nth 2 row))
      (error "Reference grammar file mismatch: %s" (car row)))))

(princ (format "reference grammar files passed: %d\n"
               (length nl-llm-grammar-files-reference-fixture)))
;;; grammar-files-test.el ends here

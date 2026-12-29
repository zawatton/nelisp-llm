;;; convert-apertus1p5-vocab-test.el --- Apertus 1.5 special vocab parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_APERTUS1P5_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-apertus1p5-special-token-operations
                    (gethash "added_tokens" case)))
           (expected (gethash "expected" case))
           (error-case (gethash "error" expected))
           (actual-ops (if error-case (nth 2 actual) (nth 1 actual)))
           (operations
            (mapcar (lambda (operation)
                      (cons (symbol-name (car operation)) (cdr operation)))
                    actual-ops)))
      (if error-case
          (unless (and (eq (car actual) :error)
                       (equal (nth 1 actual) error-case)
                       (equal operations (gethash "operations" expected)))
            (error "Apertus 1.5 missing-token mismatch in %s: %S != %S"
                   (gethash "name" case) actual expected))
        (unless (and (eq (car actual) :ok)
                     (equal operations (gethash "operations" expected)))
          (error "Apertus 1.5 special-token mismatch in %s: %S != %S"
                 (gethash "name" case) actual expected)))
      (setq count (1+ count))))
  (princ (format "Apertus 1.5 special-token parity: %d cases\n" count)))
;;; convert-apertus1p5-vocab-test.el ends here

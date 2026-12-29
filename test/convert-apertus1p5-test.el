;;; convert-apertus1p5-test.el --- Apertus 1.5 vocab size parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_APERTUS1P5_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (actual (nl-llm-convert-apertus1p5-vocab-size-out hparams))
           (expected (gethash "expected" case)))
      (if (gethash "error" expected)
          (unless (equal (nth 1 actual) (gethash "error" expected))
            (error "Apertus 1.5 error mismatch in %s: %S != %S"
                   (gethash "name" case) actual expected))
        (let ((operation (nth 1 actual)))
          (unless (and (eq (car actual) :ok)
                       (equal (cons (symbol-name (car operation)) (cdr operation))
                              (car (gethash "operations" expected))))
            (error "Apertus 1.5 metadata mismatch in %s: %S != %S"
                   (gethash "name" case) actual expected))))
      (setq count (1+ count))))
  (princ (format "Apertus 1.5 vocab-size parity: %d cases\n" count)))
;;; convert-apertus1p5-test.el ends here

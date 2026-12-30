;;; convert-aion-test.el --- Aion metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-aion)

(let* ((file (getenv "CONVERT_AION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (let* ((expected (gethash "vocab_operations" (car cases)))
         (actual (mapcar (lambda (operation)
                           (cons (symbol-name (car operation)) (cdr operation)))
                         (nl-llm-convert-aion-vocab-operations))))
    (unless (equal actual expected)
      (error "Aion vocabulary call mismatch: %S != %S" actual expected)))
  (dolist (case cases)
    (let* ((config (gethash "config" case))
           (actual (nl-llm-convert-aion-gguf-operations
                    (let ((hparams (make-hash-table :test 'equal)))
                      (puthash "layer_types" (gethash "layer_types" config) hparams)
                      (puthash "sliding_window" (gethash "sliding_window" config) hparams)
                      hparams)
                    (gethash "rope_parameters" config)))
           (expected (gethash "expected" case)))
      (if (gethash "error" expected)
          (unless (equal (nth 1 actual) (gethash "error" expected))
            (error "Aion error mismatch in %s: %S != %S"
                   (gethash "name" case) actual expected))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (equal operations (gethash "operations" expected))
            (error "Aion metadata mismatch in %s: %S != %S"
                   (gethash "name" case) operations expected))))
      (setq count (1+ count))))
  (princ (format "Aion metadata parity: %d cases\n" count)))
;;; convert-aion-test.el ends here

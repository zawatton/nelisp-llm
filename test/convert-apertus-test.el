;;; convert-apertus-test.el --- Apertus xIELU stream parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_APERTUS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((state (make-hash-table :test 'equal))
          (actual nil)
          (layer-count (gethash "layer_count" case)))
      (dolist (event (gethash "events" case))
        (let ((operation (nl-llm-convert-apertus-xielu-step
                          (nth 0 event) (nth 1 event) (nth 2 event)
                          layer-count state)))
          (when operation
            (push (list (symbol-name (car operation)) (cadr operation)) actual))))
      (setq actual (nreverse actual))
      (unless (equal actual (gethash "operations" case))
        (error "Apertus xIELU mismatch in %s: %S != %S"
               (gethash "name" case) actual (gethash "operations" case)))
      (setq count (1+ count))))
  (princ (format "Apertus xIELU stream parity: %d cases\n" count)))
;;; convert-apertus-test.el ends here

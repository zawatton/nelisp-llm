;;; convert-beam-prepare-test.el --- Beam prepare_tensors parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_PREPARE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let ((state (make-hash-table :test 'equal))
          (actual-error nil))
      (dolist (entry (gethash "entries" case))
        (let* ((key (cons (nth 0 entry) (nth 1 entry)))
               (size (nth 2 entry))
               (experts (or (gethash key state)
                            (let ((table (make-hash-table :test 'eql)))
                              (puthash key table state)
                              table))))
          (dotimes (id size) (puthash id t experts))))
      (setq actual-error
            (condition-case error-data
                (progn
                  (nl-llm-convert-beam-check-unprocessed-experts state)
                  nil)
              (error (error-message-string error-data))))
      (unless (equal actual-error (gethash "expected_error" case))
        (error "Beam prepare_tensors mismatch in %s: %S != %S"
               (gethash "name" case) actual-error
               (gethash "expected_error" case)))
      (setq count (1+ count))))
  (princ (format "Beam prepare_tensors parity: %d cases\n" count)))
;;; convert-beam-prepare-test.el ends here

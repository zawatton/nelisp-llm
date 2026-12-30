;;; convert-beam-experts-test.el --- Beam expert tensor parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_EXPERTS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let* ((state (make-hash-table :test 'equal))
           (actual-outputs nil)
           (actual-error
            (condition-case error-data
                (progn
                  (dolist (event (gethash "events" case))
                    (let ((result
                           (nl-llm-convert-beam-expert-step
                            (format "model.layers.%d.mlp.experts.%s.%s.weight"
                                    (gethash "block_id" event)
                                    (gethash "expert_id" event)
                                    (gethash "projection" event))
                            (gethash "value" event)
                            (gethash "block_id" event)
                            (gethash "expert_count" case)
                            state)))
                      (when result
                        (push (list (nth 0 result) (append (nth 1 result) nil))
                              actual-outputs))))
                  nil)
              (error (error-message-string error-data))))
           (expected-error (gethash "expected_error" case))
           (expected-outputs
            (mapcar (lambda (output)
                      (list (gethash "name" output)
                            (gethash "data" output)))
                    (gethash "expected_outputs" case)))
           (actual-outputs (nreverse actual-outputs)))
      (unless (and (equal actual-error expected-error)
                   (equal actual-outputs expected-outputs))
        (error "Beam expert mismatch in %s: outputs %S != %S; error %S != %S"
               (gethash "name" case) actual-outputs expected-outputs
               actual-error expected-error))
      (setq count (1+ count))))
  (princ (format "Beam expert tensor parity: %d cases\n" count)))
;;; convert-beam-experts-test.el ends here

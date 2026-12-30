;;; convert-beam-modify-test.el --- Beam modify_tensors parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((state (make-hash-table :test 'equal))
          (actual-outputs nil)
          (actual-error nil)
          (hparams (gethash "hparams" case)))
      (setq actual-error
            (condition-case error-data
                (progn
                  (dolist (event (gethash "events" case))
                    (let ((outputs
                           (nl-llm-convert-beam-modify-tensor-step
                            (gethash "name" event)
                            (gethash "value" event)
                            (gethash "shape" event)
                            (let ((block-id (gethash "block_id" event)))
                              (unless (eq block-id :null) block-id))
                            (gethash "dense_leading_count" case)
                            hparams
                            (gethash "num_experts" hparams)
                            state
                            (lambda (name data _block-id)
                              (list (list name data))))))
                      (dolist (output outputs)
                        (push (list (car output)
                                    (if (vectorp (cadr output))
                                        (append (cadr output) nil)
                                      (cadr output)))
                              actual-outputs))))
                  nil)
              (error (error-message-string error-data))))
      (setq actual-outputs (nreverse actual-outputs))
      (let ((expected-error (gethash "expected_error" case))
            (expected-outputs
             (mapcar (lambda (output)
                       (list (gethash "name" output) (gethash "data" output)))
                     (gethash "expected_outputs" case))))
        (when (eq expected-error :null) (setq expected-error nil))
        (unless (and (equal actual-error expected-error)
                     (equal actual-outputs expected-outputs))
          (error "Beam modify_tensors mismatch in %s: outputs %S != %S; error %S != %S"
                 (gethash "name" case) actual-outputs expected-outputs
                 actual-error expected-error)))
      (setq count (1+ count))))
  (princ (format "Beam modify_tensors parity: %d streams\n" count)))
;;; convert-beam-modify-test.el ends here

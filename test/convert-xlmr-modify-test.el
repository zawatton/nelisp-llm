;;; convert-xlmr-modify-test.el --- XLM-RoBERTa modify parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_XLMR_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((writer-calls nil) (failed nil) (outputs nil))
      (condition-case _error
          (setq outputs
                (nl-llm-convert-xlmr-modify-tensor-step
                 (gethash "tensor_name" case) (gethash "values" case) nil
                 (gethash "offset" case) (gethash "lora_names" case)
                 (lambda (name)
                   (or (gethash name (gethash "mapping" case)) name))
                 (lambda (adapter name matrix dtype)
                   (push (list adapter name matrix dtype) writer-calls))
                 (lambda (name data _bid) (list (list name data)))))
        (error (setq failed _error)))
      (setq writer-calls (nreverse writer-calls))
      (if (gethash "expected_error" case)
          (unless failed
            (error "XLM-RoBERTa modify expected an assertion in %s"
                   (gethash "name" case)))
        (unless (and (not failed)
                     (equal outputs (gethash "expected_outputs" case))
                     (equal writer-calls (gethash "expected_writer_calls" case)))
          (error "XLM-RoBERTa modify mismatch in %s failed=%S: out=%S/%S writes=%S/%S"
                 (gethash "name" case) failed outputs (gethash "expected_outputs" case)
                 writer-calls (gethash "expected_writer_calls" case))))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa modify_tensors parity: %d cases\n" count)))
;;; convert-xlmr-modify-test.el ends here

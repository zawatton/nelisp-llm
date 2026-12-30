;;; convert-xlmr-lora-parameters-test.el --- LoRA metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_XLMR_LORA_PARAMETERS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((instructions (gethash "instructions" case))
           (alpha (gethash "alpha" case))
           (failed nil)
           (operations
            (condition-case _error
                (nl-llm-convert-xlmr-lora-parameter-operations
                 (gethash "names" case)
                 (if (eq alpha :null) :null alpha)
                 (if (eq instructions :null) nil instructions))
              (error (setq failed t) nil)))
           (result (mapcar (lambda (operation)
                             (append (list (car operation) (symbol-name (cadr operation)))
                                     (cddr operation)))
                           operations)))
      (if (gethash "expected_error" case)
          (unless failed
            (error "XLM-RoBERTa LoRA metadata expected an assertion in %s"
                   (gethash "name" case)))
        (unless (and (not failed) (equal result (gethash "expected" case)))
          (error "XLM-RoBERTa LoRA metadata mismatch in %s: %S != %S"
                 (gethash "name" case) result (gethash "expected" case))))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa LoRA metadata parity: %d cases\n" count)))
;;; convert-xlmr-lora-parameters-test.el ends here

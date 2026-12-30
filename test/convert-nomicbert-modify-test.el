;;; convert-nomicbert-modify-test.el --- NomicBERT tensor parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_NOMICBERT_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (make-hash-table :test 'equal))
           (_ (puthash "n_inner" (gethash "n_inner" case) hparams))
           (_ (puthash "n_embd" (gethash "n_embd" case) hparams))
           (_ (puthash "num_experts" (gethash "num_experts" case) hparams))
           (_ (unless (eq (gethash "num_local_experts" case :missing) :missing)
                (puthash "num_local_experts" (gethash "num_local_experts" case) hparams)))
           (data (gethash "values" case))
           (shape (list (length data)))
           (result (nl-llm-convert-nomicbert-modify-tensor-step
                    (gethash "name_tensor" case) data shape hparams 3
                    (lambda (name tensor final-shape _block)
                      (list (list name final-shape tensor)))))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "NomicBERT modify mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "NomicBERT tensor-modification parity: %d cases\n" count)))
;;; convert-nomicbert-modify-test.el ends here

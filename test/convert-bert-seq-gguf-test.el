;;; convert-bert-seq-gguf-test.el --- BERT classifier metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bert-seq-gguf-test--canonical (value)
  "Return a stable recursive representation for JSON VALUE."
  (cond ((hash-table-p value)
         (let (entries)
           (maphash (lambda (key item)
                      (push (cons key (convert-bert-seq-gguf-test--canonical item)) entries)) value)
           (cons 'object (sort entries (lambda (a b) (string< (car a) (car b)))))))
        ((eq value :null) :null)
        ((eq value :false) :false)
        ((or (consp value) (and (vectorp value) (not (stringp value))))
         (mapcar #'convert-bert-seq-gguf-test--canonical value))
        (t value)))

(let* ((file (getenv "CONVERT_BERT_SEQ_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (operations (nl-llm-convert-bert-sequence-classification-gguf-operations
                        hparams (gethash "tensor_names" case)))
           (expected-hparams (gethash "expected_hparams" case))
           (expected-operations (gethash "expected_operations" case)))
      (unless (and (equal (convert-bert-seq-gguf-test--canonical hparams)
                          (convert-bert-seq-gguf-test--canonical expected-hparams))
                   (equal (mapcar (lambda (operation)
                                    (cons (symbol-name (car operation)) (cdr operation)))
                                  operations)
                          expected-operations))
        (error "BERT classifier metadata mismatch in %s: %S %S"
               (gethash "name" case) hparams operations))
      (setq count (1+ count))))
  (princ (format "BERT classifier metadata parity: %d cases\n" count)))
;;; convert-bert-seq-gguf-test.el ends here

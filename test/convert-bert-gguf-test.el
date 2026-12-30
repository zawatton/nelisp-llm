;;; convert-bert-gguf-test.el --- BERT metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bert-gguf-test--normalize (value)
  "Convert operation symbols in VALUE to the generator's JSON form."
  (cond ((eq value :false) :false)
        ((symbolp value) (symbol-name value))
        ((consp value) (mapcar #'convert-bert-gguf-test--normalize value))
        (t value)))

(let* ((file (getenv "CONVERT_BERT_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((labels (when (equal (gethash "labels_kind" case) "mapping")
                     (mapcar (lambda (entry)
                               (cons (gethash "key" entry)
                                     (gethash "value" entry)))
                             (gethash "entries" case))))
           (pooling (mapcar (lambda (operation)
                              (cons (intern (car operation)) (cdr operation)))
                            (gethash "pooling_operations" case)))
           (result (condition-case error-data
                       (convert-bert-gguf-test--normalize
                        (nl-llm-convert-bert-gguf-operations labels pooling))
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error))
           (expected (gethash "expected_operations" case)))
      (unless (if expected-error
                  (equal result expected-error)
                (equal result expected))
        (error "BERT metadata mismatch in %s: %S != %S"
               (gethash "name" case) result
               (if expected-error expected-error expected)))
      (setq count (1+ count))))
  (princ (format "BERT metadata parity: %d cases\n" count)))
;;; convert-bert-gguf-test.el ends here

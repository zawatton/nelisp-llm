;;; convert-bert-xlmr-test.el --- XLM-RoBERTa init parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bert-xlmr-test--canonical (value)
  "Return a stable recursive representation for JSON VALUE."
  (cond ((hash-table-p value)
         (let (entries)
           (maphash (lambda (key item)
                      (push (cons key (convert-bert-xlmr-test--canonical item)) entries)) value)
           (cons 'object (sort entries (lambda (a b) (string< (car a) (car b)))))))
        ((eq value :null) :null)
        ((eq value :false) :false)
        ((or (consp value) (and (vectorp value) (not (stringp value))))
         (mapcar #'convert-bert-xlmr-test--canonical value))
        (t value)))

(let* ((file (getenv "CONVERT_BERT_XLMR_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (offset (condition-case error-data
                       (nl-llm-convert-bert-xlmr-tokenizer-init hparams)
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error))
           (expected-offset (gethash "expected_offset" case))
           (expected-hparams (gethash "expected_hparams" case)))
      (unless (if expected-error
                  (and (stringp offset) (equal offset expected-error))
                (and (equal (if (null offset) :null offset) expected-offset)
                     (equal (convert-bert-xlmr-test--canonical hparams)
                            (convert-bert-xlmr-test--canonical expected-hparams))))
        (error "XLM-RoBERTa init mismatch in %s: offset=%S, hparams=%S"
               (gethash "name" case) offset hparams))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa init parity: %d cases\n" count)))
;;; convert-bert-xlmr-test.el ends here

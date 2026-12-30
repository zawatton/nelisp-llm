;;; convert-roberta-init-test.el --- RoBERTa initializer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-roberta-init-test--canonical (value)
  "Return a stable recursive representation for JSON VALUE."
  (cond ((hash-table-p value)
         (let (entries)
           (maphash (lambda (key item)
                      (push (cons key (convert-roberta-init-test--canonical item)) entries)) value)
           (cons 'object (sort entries (lambda (a b) (string< (car a) (car b)))))))
        ((eq value :null) :null)
        ((eq value :false) :false)
        ((or (consp value) (and (vectorp value) (not (stringp value))))
         (mapcar #'convert-roberta-init-test--canonical value))
        (t value)))

(let* ((file (getenv "CONVERT_ROBERTA_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (offset (nl-llm-convert-bert-xlmr-tokenizer-init hparams))
           (expected-offset (gethash "expected_offset" case))
           (expected-hparams (gethash "expected_hparams" case)))
      (unless (and (equal (if (null offset) :null offset) expected-offset)
                   (equal (convert-roberta-init-test--canonical hparams)
                          (convert-roberta-init-test--canonical expected-hparams)))
        (error "RoBERTa initializer mismatch in %s: offset=%S hparams=%S"
               (gethash "name" case) offset hparams))
      (setq count (1+ count))))
  (princ (format "RoBERTa initializer parity: %d cases\n" count)))
;;; convert-roberta-init-test.el ends here

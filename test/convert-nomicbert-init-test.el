;;; convert-nomicbert-init-test.el --- NomicBERT init parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-nomicbert-init-test--canonical (value)
  "Return a stable recursive representation for JSON VALUE."
  (cond ((hash-table-p value)
         (let (entries)
           (maphash (lambda (key item)
                      (push (cons key (convert-nomicbert-init-test--canonical item)) entries)) value)
           (cons 'object (sort entries (lambda (a b) (string< (car a) (car b)))))))
        ((eq value :null) :null)
        ((eq value :false) :false)
        ((or (consp value) (and (vectorp value) (not (stringp value))))
         (mapcar #'convert-nomicbert-init-test--canonical value))
        (t value)))

(let* ((file (getenv "CONVERT_NOMICBERT_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (xlmr (if (eq (gethash "xlmr" case) :false) :false t))
           (result (condition-case error-data
                       (nl-llm-convert-nomicbert-init hparams xlmr)
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error)))
      (unless
          (if expected-error
              (and (stringp result) (equal result expected-error))
            (and (eq (plist-get result :is-moe)
                     (if (eq (gethash "expected_is_moe" case) :false) :false t))
                 (equal (plist-get result :architecture)
                        (gethash "expected_architecture" case))
                 (equal (if (null (plist-get result :position-offset))
                            :null (plist-get result :position-offset))
                        (gethash "expected_position_offset" case))
                 (equal (convert-nomicbert-init-test--canonical hparams)
                        (convert-nomicbert-init-test--canonical
                         (gethash "expected_hparams" case)))))
        (error "NomicBERT init mismatch in %s: %S" (gethash "name" case) result))
      (setq count (1+ count))))
  (princ (format "NomicBERT initializer parity: %d cases\n" count)))
;;; convert-nomicbert-init-test.el ends here

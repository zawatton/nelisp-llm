;;; convert-baichuan-modify-test.el --- Baichuan packed QKV parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAICHUAN_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual nil) (actual-error nil))
      (condition-case error-data
          (setq actual
                (mapcar (lambda (pair) (list (car pair) (cdr pair)))
                        (nl-llm-convert-baichuan-modify-pack
                         (gethash "values" case) (gethash "source_name" case)
                         (gethash "block" case)
                         (let ((hparams (make-hash-table :test 'equal)))
                           (puthash "num_attention_heads" (gethash "heads" case) hparams)
                           (puthash "num_key_value_heads" (gethash "heads_kv" case) hparams)
                           hparams))))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "Baichuan modify error mismatch in %s: %S != %S"
                     (gethash "name" case) actual-error expected-error))
          (unless (equal actual (gethash "expected" case))
            (error "Baichuan packed-QKV mismatch in %s: %S != %S"
                   (gethash "name" case) actual (gethash "expected" case)))))
      (setq count (1+ count))))
  (princ (format "Baichuan packed-QKV parity: %d cases\n" count)))
;;; convert-baichuan-modify-test.el ends here

;;; convert-vocab-base-test.el --- base tokenizer vocabulary parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_VOCAB_BASE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false)))
       (count 0))
  (dolist (case cases)
    (let ((added (make-hash-table :test 'equal))
          (decoder (make-hash-table :test 'eql))
          (decode (make-hash-table :test 'equal)))
      (dolist (entry (gethash "added" case)) (puthash (car entry) (cadr entry) added))
      (dolist (entry (gethash "decoder" case))
        (puthash (car entry) (cadr entry) decoder))
      (maphash (lambda (key value) (puthash key value decode)) (gethash "decode" case))
      (let* ((result
              (nl-llm-convert-vocab-build-base
               (mapcar (lambda (entry) (cons (car entry) (cadr entry)))
                       (gethash "vocab" case))
               (gethash "size" case) added decoder
               (gethash "pre" case)
               (lambda (token) (gethash token decode token))))
             (actual-tokens (plist-get result :tokens))
             (actual-types (plist-get result :types)))
        (unless (and (equal actual-tokens (gethash "tokens" case))
                     (equal actual-types (gethash "types" case))
                     (equal (plist-get result :pre) (gethash "pre" case)))
          (error "base vocabulary mismatch case %d: %S" count result)))
      (setq count (1+ count))))
  (princ (format "base vocabulary parity: %d reference cases\n" count)))
;;; convert-vocab-base-test.el ends here

;;; convert-arctic-vocab-test.el --- Arctic added-token parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_ARCTIC_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'alist :array-type 'list
                                   :false-object :false :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case error-data
                       (list :ok
                             (nl-llm-convert-arctic-added-token-overlays
                              (nl-llm-convert--object-get case "decoder")
                              (nl-llm-convert--object-get case "config")
                              (nl-llm-convert--object-get case "vocab_size")))
                     (error (list :error (error-message-string error-data)))))
           (expected-error (nl-llm-convert--object-get case "error"))
           (expected (unless expected-error
                       (mapcar (lambda (update)
                                 (list (nl-llm-convert--object-get update "id")
                                       (nl-llm-convert--object-get update "content")
                                       (nl-llm-convert--object-get update "type")
                                       (nl-llm-convert--object-get update "score")))
                               (nl-llm-convert--object-get case "updates"))))
           (normalized
            (when (eq (car actual) :ok)
              (mapcar (lambda (overlay)
                        (list (nth 0 overlay) (nth 1 overlay)
                              (nth 2 overlay) (nth 3 overlay)))
                      (cadr actual)))))
      (if expected-error
          (unless (and (eq (car actual) :error) (equal (cadr actual) expected-error))
            (error "Arctic token overlay error mismatch in %s: %S != %S"
                   (nl-llm-convert--object-get case "name") actual expected-error))
        (unless (and (eq (car actual) :ok) (equal normalized expected))
          (error "Arctic token overlay mismatch in %s: %S != %S"
                 (nl-llm-convert--object-get case "name") normalized expected)))
      (setq count (1+ count))))
  (princ (format "Arctic token overlay parity: %d cases\n" count)))
;;; convert-arctic-vocab-test.el ends here

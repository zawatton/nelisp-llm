;;; convert-text-hparams-test.el --- TextModel hparam parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-text-test-normalize (value)
  "Convert JSON VALUE into a structural comparison form."
  (cond
   ((hash-table-p value)
    (let (result)
      (maphash (lambda (key item)
                 (push (cons key (convert-text-test-normalize item)) result)) value)
      (sort result (lambda (left right) (string< (car left) (car right))))))
   ((consp value) (mapcar #'convert-text-test-normalize value))
   (t value)))

(defun convert-text-test-case (case)
  "Return non-nil when CASE agrees with the Lisp TextModel hparam port."
  (let* ((input (gethash "input" case))
         (expected (gethash "expected" case))
         (expected-ok (eq (gethash "ok" expected) t)))
    (condition-case error-data
        (let* ((actual (nl-llm-convert-prepare-text-hparams input))
               (value (gethash "value" expected)))
          (and expected-ok
               (equal (convert-text-test-normalize (gethash "hparams" value))
                      (convert-text-test-normalize (plist-get actual :hparams)))
               (equal (gethash "block_count" value)
                      (plist-get actual :block-count))
               (equal (convert-text-test-normalize (gethash "rope_parameters" value))
                      (convert-text-test-normalize (plist-get actual :rope-parameters)))))
      (error (and (not expected-ok)
                  (equal (error-message-string error-data)
                         (gethash "error" expected)))))))

(let* ((file (getenv "CONVERT_TEXT_HPARAM_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false)))
       (failed 0))
  (dolist (case cases)
    (unless (convert-text-test-case case)
      (setq failed (1+ failed))
      (when (< failed 6)
        (princ (format "TextModel hparam mismatch: %S expected=%S input=%S\n"
                       (gethash "source" case) (gethash "expected" case)
                       (gethash "input" case))))))
  (when (> failed 0) (error "%d TextModel hparam cases failed" failed))
  (princ (format "TextModel hparam parity: %d cases\n" (length cases))))
;;; convert-text-hparams-test.el ends here

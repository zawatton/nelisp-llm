;;; gguf-random-test.el --- broad seeded GGUF parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-gguf)

(defun gguf-random-equal (expected actual)
  "Compare EXPECTED and ACTUAL recursively without numeric tolerance."
  (cond
   ((and (vectorp expected) (vectorp actual)
         (not (stringp expected)) (not (stringp actual))
         (= (length expected) (length actual)))
    (let ((index 0) (same t))
      (while (and same (< index (length expected)))
        (setq same (gguf-random-equal (aref expected index) (aref actual index))
              index (1+ index)))
      same))
   ((and (numberp expected) (numberp actual)) (= expected actual))
   (t (equal expected actual))))

(let* ((dir (or (getenv "GGUF_RANDOM_DIR") "/tmp/gguf-random"))
       (files (directory-files dir nil "\\`expected-[0-9]+\\.json\\'"))
       (total 0) (seed-count 0))
  (dolist (expected-file files)
    (let* ((seed (string-match "[0-9]+" expected-file))
           (fixture (expand-file-name
                     (concat "random-" (match-string 0 expected-file) ".gguf") dir))
           (expected (with-temp-buffer
                       (insert-file-contents (expand-file-name expected-file dir))
                       (goto-char (point-min))
                       (json-parse-buffer :object-type 'hash-table :array-type 'array
                                          :false-object nil)))
           (gguf (nl-llm-gguf-open fixture))
           (count 0))
      (maphash
       (lambda (key value)
         (let ((actual (nl-llm-gguf-get gguf key)))
           (unless (gguf-random-equal value actual)
             (error "seeded reference mismatch at %s: got %S expected %S"
                    key actual value))
           (setq count (1+ count))))
       expected)
      (unless (= count 192) (error "seed %s expected 192 values, got %d" seed count))
      (setq total (+ total count) seed-count (1+ seed-count))))
  (unless (= seed-count 16) (error "expected 16 random seeds, got %d" seed-count))
  (princ (format "%d values match b13726 across %d seeds\n" total seed-count)))

;;; gguf-random-test.el ends here

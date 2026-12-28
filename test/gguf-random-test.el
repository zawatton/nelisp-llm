;;; gguf-random-test.el --- seeded GGUF value parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-gguf)

(let* ((dir (or (getenv "GGUF_RANDOM_DIR") "/tmp/gguf-random"))
       (fixture (expand-file-name "random.gguf" dir))
       (expected (with-temp-buffer
                   (insert-file-contents (expand-file-name "expected.json" dir))
                   (goto-char (point-min))
                   (json-parse-buffer :object-type 'hash-table :array-type 'array
                                      :false-object nil)))
       (gguf (nl-llm-gguf-open fixture))
       (count 0))
  (maphash
   (lambda (key value)
     (let ((actual (nl-llm-gguf-get gguf key)))
       (unless (equal actual value)
         (error "seeded reference mismatch at %s: got %S expected %S"
                key actual value))
       (setq count (1+ count))))
   expected)
  (unless (= count 1000) (error "expected 1000 random values, got %d" count)))

(princ "1,000 seeded GGUF values match b13726\n")
;;; gguf-random-test.el ends here

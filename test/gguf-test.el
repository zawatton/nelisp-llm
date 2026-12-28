;;; gguf-test.el --- GGUF reference parity tests -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-gguf)

(let* ((dir (file-name-directory (or load-file-name buffer-file-name)))
       (fixture (expand-file-name "fixtures/gguf-metadata.gguf" dir))
       (expected-file (expand-file-name "fixtures/gguf-metadata.json" dir))
       (expected (with-temp-buffer
                   (insert-file-contents expected-file)
                   (goto-char (point-min))
                   (json-parse-buffer :object-type 'hash-table
                                      :array-type 'array :false-object nil)))
       (gguf (nl-llm-gguf-open fixture))
       (values (gethash "values" expected)))
  (unless (= (nl-llm-gguf-version gguf) (gethash "version" expected))
    (error "reference version mismatch"))
  (maphash
   (lambda (key value)
     (let ((actual (nl-llm-gguf-get gguf key)))
       (unless (equal actual value)
         (error "reference value mismatch for %s: got %S expected %S"
                key actual value))))
   values)
  (unless (= (hash-table-count (nl-llm-gguf-tensors gguf)) 0)
    (error "reference tensor count mismatch")))

(princ "GGUF metadata matches b13726 reference\n")
;;; gguf-test.el ends here

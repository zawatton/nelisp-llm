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
  (let* ((tensor-file (expand-file-name "fixtures/gguf-tensors.gguf" dir))
         (tensor-gguf (nl-llm-gguf-open tensor-file))
         (tensors (gethash "tensors" expected)))
    (unless (= (hash-table-count (nl-llm-gguf-tensors tensor-gguf)) (length tensors))
      (error "reference tensor count mismatch"))
    (dotimes (i (length tensors))
      (let* ((wanted (aref tensors i))
             (name (gethash "name" wanted))
             (actual (nl-llm-gguf-tensor tensor-gguf name))
             (raw (nl-llm-gguf-tensor-string tensor-gguf name))
             (hex (mapconcat (lambda (byte) (format "%02x" byte))
                             (string-to-list raw) "")))
        (unless (and actual
                     (equal (plist-get actual :dims) (gethash "dims" wanted))
                     (= (plist-get actual :type) (gethash "type" wanted))
                     (= (plist-get actual :offset) (gethash "offset" wanted))
                     (= (plist-get actual :bytes) (/ (length (gethash "bytes" wanted)) 2))
                     (equal hex (gethash "bytes" wanted)))
          (error "reference tensor mismatch for %s" name))))
    (let* ((tensor (nl-llm-gguf-tensor tensor-gguf "test.f32"))
           (slice (nl-llm-gguf-tensor-string tensor-gguf "test.f32" 4 4)))
      (unless (and (= (length slice) 4)
                   (equal (plist-get tensor :bytes) 16))
        (error "tensor byte range mismatch"))
      (unless (condition-case nil
                  (progn (nl-llm-gguf-tensor-string tensor-gguf "test.f32" 15 2) nil)
                (error t))
        (error "out-of-range tensor read was accepted")))))

(princ "GGUF metadata matches b13726 reference\n")
;;; gguf-test.el ends here

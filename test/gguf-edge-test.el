;;; gguf-edge-test.el --- compare GGUF malformed headers with b13726 -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-gguf)

(let* ((case-dir (getenv "GGUF_CASE_DIR"))
       (cases-file (expand-file-name "expected.json" case-dir))
       (cases (with-temp-buffer
                (insert-file-contents cases-file)
                (goto-char (point-min))
                (json-parse-buffer :object-type 'hash-table :array-type 'array
                                   :false-object nil)))
       (results (make-vector (length cases) nil)))
  (dotimes (i (length cases))
    (let* ((case (aref cases i))
           (path (gethash "file" case))
           (accepted (condition-case nil
                         (progn (nl-llm-gguf-open path) t)
                       (error nil))))
      (aset results i
            (let ((row (make-hash-table :test 'equal)))
              (puthash "name" (gethash "name" case) row)
              (puthash "accepted" (if accepted t :false) row)
              row))))
  (with-temp-file (expand-file-name
                   (concat "results-" (or (getenv "GGUF_RUNTIME_NAME") "unknown") ".json")
                   case-dir)
    (insert (json-serialize results))))

(princ "GGUF edge-case comparisons recorded\n")
;;; gguf-edge-test.el ends here

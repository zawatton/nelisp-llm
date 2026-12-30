;;; convert-januspro-modify-test.el --- Janus-Pro tensor modify parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-januspro)

(let* ((path (or (getenv "CONVERT_JANUSPRO_MODIFY_CASES")
                 "/tmp/convert-januspro-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (tensor-map (nl-llm-convert-build-tensor-map "MMPROJ" 8))
       (count 0))
  (dolist (case cases)
    (let* ((sentinel (make-symbol "tensor"))
           (actual
            (condition-case err
                (list :output
                      (mapcar (lambda (pair)
                                (list (car pair)
                                      (eq (if (consp (cdr pair))
                                              (cadr pair) (cdr pair))
                                          sentinel)))
                              (nl-llm-convert-januspro-vision-modify-tensors
                               sentinel (gethash "name" case) (gethash "bid" case)
                               tensor-map)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-output (gethash "output" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Janus-Pro modify case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car actual) :output)
                     (equal (cadr actual) expected-output))
          (error "Janus-Pro modify case %s: expected %S, got %S"
                 (gethash "label" case) expected-output actual)))
      (setq count (1+ count))))
  (princ (format "Janus-Pro modify parity: %d cases\n" count)))

;;; convert-januspro-modify-test.el ends here

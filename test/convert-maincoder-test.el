;;; convert-maincoder-test.el --- Maincoder parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'json)
(require 'nl-llm-convert-maincoder)

(let* ((path (or (getenv "CONVERT_MAINCODER_CASES")
                 "/tmp/convert-maincoder-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (missing (make-symbol "missing"))
       (count 0))
  (cl-labels ((deep-equal (left right)
                (cond ((and (hash-table-p left) (hash-table-p right))
                       (and (= (hash-table-count left) (hash-table-count right))
                            (let ((same t))
                              (maphash (lambda (key value)
                                         (let ((other (gethash key right missing)))
                                           (unless (and (not (eq other missing))
                                                        (deep-equal value other))
                                             (setq same nil))))
                                       left)
                              same)))
                      ((and (consp left) (consp right))
                       (and (deep-equal (car left) (car right))
                            (deep-equal (cdr left) (cdr right))))
                      ((and (null left) (null right)) t)
                      (t (equal left right)))))
  (dolist (case cases)
    (let* ((parent
            (mapcar (lambda (operation)
                      (cons (intern (car operation)) (cdr operation)))
                    (gethash "parent_operations" case)))
           (actual
            (condition-case err
                (list :operations
                      (nl-llm-convert-maincoder-gguf-operations
                       parent (gethash "hparams" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-operations (gethash "operations" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Maincoder case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (and (eq (car actual) :operations)
                       (deep-equal operations expected-operations))
            (error "Maincoder case %s: expected %S, got %S"
                   (gethash "label" case) expected-operations operations))))
      (setq count (1+ count))))
  (princ (format "Maincoder parameter parity: %d cases\n" count))))

;;; convert-maincoder-test.el ends here

;;; convert-qwen3vl-vision-init-test.el --- Qwen3VL vision init parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-qwen3vl-vision-init--same-json (left right)
  "Compare JSON-shaped LEFT and RIGHT recursively, including hash tables."
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t) (missing (make-symbol "missing")))
                (maphash (lambda (key value)
                           (unless (and (not (eq (gethash key right missing) missing))
                                        (convert-qwen3vl-vision-init--same-json value
                                                                               (gethash key right)))
                             (setq same nil)))
                         left)
                same)))
        ((and (listp left) (listp right))
         (and (= (length left) (length right))
              (cl-every #'identity
                        (cl-mapcar #'convert-qwen3vl-vision-init--same-json left right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_QWEN3VL_VISION_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-qwen3vl-vision-init (gethash "vision" case))
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (string-prefix-p (car (split-string expected-error ":"))
                                        (cadr actual)))
            (error "Qwen3VL vision-init error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (let ((expected (gethash "expected" case)))
          (if (eq expected :null)
              (unless (eq actual :null)
                (error "Qwen3VL absent vision config mismatch in %s: %S"
                       (gethash "name" case) actual))
            (let ((vision (car actual)) (mask (cadr actual)))
              (unless (and (hash-table-p vision)
                           (convert-qwen3vl-vision-init--same-json
                            (gethash "vision" expected) vision)
                           (convert-qwen3vl-vision-init--same-json
                            (gethash "mask" expected) mask))
                (error "Qwen3VL vision-init mismatch in %s: %S / %S"
                       (gethash "name" case) actual expected))))))
      (setq count (1+ count))))
  (princ (format "Qwen3VL vision init parity: %d cases\n" count)))

;;; convert-qwen3vl-vision-init-test.el ends here

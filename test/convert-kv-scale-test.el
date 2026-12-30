;;; convert-kv-scale-test.el --- KV cache scale preparation parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-kv-scale-deep-equal (left right)
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t))
                (maphash (lambda (key value)
                           (unless (and (not (eq (gethash key right :missing) :missing))
                                        (convert-kv-scale-deep-equal value (gethash key right)))
                             (setq same nil))) left)
                same)))
        ((and (consp left) (consp right))
         (and (convert-kv-scale-deep-equal (car left) (car right))
              (convert-kv-scale-deep-equal (cdr left) (cdr right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_KV_SCALE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((tensors (mapcar (lambda (tensor)
                              (cons (gethash "name" tensor) tensor))
                            (gethash "tensors" case)))
           (tensor-map (nl-llm-convert-build-tensor-map
                        (gethash "architecture" case) (gethash "blocks" case)))
           actual)
      (setq actual (condition-case err
                       (nl-llm-convert-prepare-kv-cache-scales tensor-map tensors)
                     (error (list :error (error-message-string err)))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (and (eq (car-safe actual) :error)
                         (equal expected-error (cadr actual)))
              (error "KV-scale error mismatch in %s: %S / %s"
                     (gethash "name" case) actual expected-error))
          (let ((expected (gethash "expected" case)))
            (unless (and (equal (car actual) (gethash "remaining" expected))
                         (convert-kv-scale-deep-equal (cadr actual) (gethash "writes" expected)))
              (error "KV-scale result mismatch in %s: %S / %S"
                     (gethash "name" case) actual expected)))))
      (setq count (1+ count))))
  (princ (format "ModelBase KV-cache scale parity: %d cases\n" count)))

;;; convert-kv-scale-test.el ends here

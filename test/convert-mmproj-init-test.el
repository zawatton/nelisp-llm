;;; convert-mmproj-init-test.el --- Mmproj initializer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-mmproj-init--equal (left right)
  "Compare JSON-shaped LEFT and RIGHT recursively."
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t) (missing (make-symbol "missing")))
                (maphash (lambda (key value)
                           (unless (and (not (eq (gethash key right missing) missing))
                                        (convert-mmproj-init--equal value (gethash key right)))
                             (setq same nil)))
                         left)
                same)))
        ((and (listp left) (listp right))
         (and (= (length left) (length right))
              (cl-every #'identity (cl-mapcar #'convert-mmproj-init--equal left right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_MMPROJ_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-mmproj-init-state
                        (gethash "hparams" case) (gethash "arch" case)
                        (gethash "mistral" case) (gethash "has_audio" case)
                        (gethash "has_vision" case) (gethash "directory" case))
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (string-prefix-p (car (split-string expected-error ":"))
                                        (cadr actual)))
            (error "Mmproj init error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (let* ((expected (gethash "expected" case))
               (actual-state (make-hash-table :test 'equal)))
          (puthash "hparams" (nth 0 actual) actual-state)
          (puthash "n_embd_text" (nth 1 actual) actual-state)
          (puthash "global" (nth 2 actual) actual-state)
          (puthash "vision" (nth 3 actual) actual-state)
          (puthash "audio" (nth 4 actual) actual-state)
          (puthash "block_count" (nth 5 actual) actual-state)
          (puthash "preprocessor" (nth 6 actual) actual-state)
          (unless (convert-mmproj-init--equal expected actual-state)
            (error "Mmproj init mismatch in %s: %S / %S"
                   (gethash "name" case) actual-state expected))))
      (setq count (1+ count))))
  (princ (format "Mmproj initializer parity: %d cases\n" count)))

;;; convert-mmproj-init-test.el ends here

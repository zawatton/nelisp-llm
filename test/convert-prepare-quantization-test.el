;;; convert-prepare-quantization-test.el --- prepare_tensors quantization state parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-prepare-quantization-deep-equal (left right)
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t))
                (maphash (lambda (key value)
                           (unless (and (gethash key right :missing)
                                        (convert-prepare-quantization-deep-equal
                                         value (gethash key right)))
                             (setq same nil))) left)
                same)))
        ((and (consp left) (consp right))
         (and (convert-prepare-quantization-deep-equal (car left) (car right))
              (convert-prepare-quantization-deep-equal (cdr left) (cdr right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_PREPARE_QUANTIZATION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (source (gethash "source" case))
           (temp (make-temp-file "nelisp-quantization-" t))
           (config-json (gethash "config_json" case))
           actual)
      (unwind-protect
          (progn
            (when config-json
              (with-temp-file (expand-file-name "hf_quant_config.json" temp)
                (insert config-json)))
            (setq actual (condition-case err
                             (nl-llm-convert-prepare-quantization-state hparams temp source)
                           (error (list :error (error-message-string err)))))
            (let ((expected-error (gethash "expected_error" case)))
              (if expected-error
                  (unless (and (eq (car-safe actual) :error)
                               (equal expected-error (cadr actual)))
                    (error "prepare_tensors quantization error mismatch in %s: %S / %s"
                           (gethash "name" case) actual expected-error))
                (unless (convert-prepare-quantization-deep-equal actual (gethash "expected" case))
                  (error "prepare_tensors quantization mismatch in %s: %S / %S"
                         (gethash "name" case) actual (gethash "expected" case)))))
            (setq count (1+ count)))
        (delete-directory temp t))))
  (princ (format "prepare_tensors quantization state parity: %d cases\n" count)))

;;; convert-prepare-quantization-test.el ends here

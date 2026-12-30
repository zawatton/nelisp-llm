;;; convert-qwen3vl-vision-modify-test.el --- Qwen3VL vision modify parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_QWEN3VL_VISION_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (tensor-map (nl-llm-convert-build-tensor-map "MMPROJ" 128))
       (count 0))
  (dolist (case cases)
    (let* ((parent (lambda (data name _bid)
                     (list (nl-llm-convert-mmproj-modify-step data name tensor-map))))
           (actual (condition-case err
                       (nl-llm-convert-qwen3vl-vision-modify
                        (gethash "tensor" case) (gethash "data" case) nil
                        (gethash "deepstack" case) parent)
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (string-prefix-p expected-error (cadr actual)))
            (error "Qwen3VL vision error mismatch in %s: %S"
                   (gethash "name" case) actual))
        (let ((expected (gethash "expected" case)))
          (unless (and (= (length actual) (length expected))
                       (cl-loop for pair in actual for oracle in expected
                                always (and (equal (car pair) (gethash "name" oracle))
                                            (equal (cdr pair) (gethash "data" oracle)))))
            (error "Qwen3VL vision output mismatch in %s: %S"
                   (gethash "name" case) actual))))
      (setq count (1+ count))))
  (princ (format "Qwen3VL vision modify parity: %d cases\n" count)))

;;; convert-qwen3vl-vision-modify-test.el ends here

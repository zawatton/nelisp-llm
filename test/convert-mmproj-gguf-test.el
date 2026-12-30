;;; convert-mmproj-gguf-test.el --- Mmproj metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MMPROJ_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-mmproj-gguf-operations
                        (gethash "ftype" case "MOSTLY_F16")
                        (gethash "vision_on" case) (gethash "audio_on" case)
                        (gethash "vision" case) (gethash "audio" case)
                        (gethash "n_embd_text" case 256)
                        '("n_layers" "num_hidden_layers" "n_layer" "num_layers" "depth"
                          "layers" "encoder_layers" "vt_num_hidden_layers")
                        (gethash "mistral" case) (gethash "preprocessor" case)
                        '(0.48145466 0.4578275 0.40821073)
                        '(0.26862954 0.26130258 0.27577711))
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (string-prefix-p (car (split-string expected-error ":"))
                                        (cadr actual)))
            (error "Mmproj metadata error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (let ((expected (gethash "expected" case)))
          (unless (and (= (length actual) (length expected))
                       (cl-loop for operation in actual for oracle in expected
                                always (and (equal (symbol-name (car operation))
                                                   (car oracle))
                                            (equal (cdr operation) (cdr oracle)))))
            (error "Mmproj metadata mismatch in %s: %S / %S"
                   (gethash "name" case) actual expected))))
      (setq count (1+ count))))
  (princ (format "Mmproj metadata parity: %d cases\n" count)))

;;; convert-mmproj-gguf-test.el ends here

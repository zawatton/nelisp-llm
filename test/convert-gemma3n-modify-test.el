;;; convert-gemma3n-modify-test.el --- Gemma3n tensor modification parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3N_MODIFY_CASES")
                 "/tmp/convert-gemma3n-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((mapping (make-hash-table :test 'equal))
           (tensor-map nil)
           (state nil)
           (outputs nil)
           failure)
      (dolist (step (gethash "steps" case))
        (puthash (gethash "name" step) (cons nil (gethash "name" step)) mapping))
      (dolist (name '("model.altup_projections.weight"
                      "model.altup_unembed_projections.weight"))
        (puthash name (cons nil name) mapping))
      (setq tensor-map (nl-llm-convert-tensor-map--make :mapping mapping))
      (catch 'stop
        (dolist (step (gethash "steps" case))
          (condition-case err
              (let* ((tensor (list :shape (gethash "shape" step)
                                   :data (gethash "data" step)))
                     (result
                      (nl-llm-convert-gemma3n-modify-step
                       (gethash "name" step) tensor tensor-map
                       (gethash "hparams" case) state)))
                (setq state (plist-get result :state))
                (setq outputs
                      (append outputs
                              (list (mapcar (lambda (output)
                                              (list (car output)
                                                    (plist-get (cdr output) :shape)
                                                    (plist-get (cdr output) :data)))
                                            (plist-get result :outputs))))))
            (error (setq failure (error-message-string err))
                   (throw 'stop nil)))))
      (let* ((expected (gethash "expected" case))
             (expected-error (gethash "error" expected)))
        (if expected-error
            (unless (and (equal failure expected-error)
                         (equal outputs (gethash "outputs" expected)))
              (error "Gemma3n modify case %s expected %S, got error %S outputs %S"
                     (gethash "label" case) expected failure outputs))
          (unless (and (null failure)
                       (equal outputs (gethash "outputs" expected)))
            (error "Gemma3n modify case %s expected %S, got %S"
                   (gethash "label" case) expected outputs)))))
    (setq count (1+ count)))
  (princ (format "Gemma3n modify parity: %d cases passed\n" count)))

;;; convert-gemma3n-modify-test.el ends here

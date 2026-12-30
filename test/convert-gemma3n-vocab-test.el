;;; convert-gemma3n-vocab-test.el --- Gemma3n vocab parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(defun convert-gemma3n-vocab--json-value (value)
  (cond ((eq value :null) nil)
        ((or (eq value t) (eq value :true)) t)
        ((eq value :true) t)
        ((eq value :false) :false)
        ((consp value) (mapcar #'convert-gemma3n-vocab--json-value value))
        (t value)))

(let* ((path (or (getenv "CONVERT_GEMMA3N_VOCAB_CASES")
                 "/tmp/convert-gemma3n-vocab-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (make-hash-table :test 'equal))
           (has-key (not (eq (gethash "has_key" case) :false)))
           (value (convert-gemma3n-vocab--json-value (gethash "value" case)))
           (present (not (eq (gethash "tokenizer_present" case) :false)))
           seen
           (expected-calls
            (convert-gemma3n-vocab--json-value (gethash "calls" case))))
      (puthash "vocab_size" 262400 hparams)
      (when has-key (puthash "vocab_size_per_layer_input" value hparams))
      (let ((ops
             (nl-llm-convert-gemma3n-without-layer-vocab
              hparams
              (lambda (effective)
                (let* ((missing (make-symbol "missing"))
                       (entry (gethash "vocab_size_per_layer_input"
                                       effective missing)))
                  (setq seen
                        (list (if (eq entry missing) :false t)
                              (if (eq entry missing) nil entry))))
                (nl-llm-convert-gemma3-vocab-operations present)))))
        (unless (equal ops (nl-llm-convert-gemma3-vocab-operations present))
          (error "Gemma3n vocab ops case %s: %S" count ops)))
      (unless (equal (nl-llm-convert-gemma3n-vocab-operations hparams present)
                     (nl-llm-convert-gemma3-vocab-operations present))
        (error "Gemma3n vocab dispatch case %s" count))
      (let ((actual-calls
             (append
              (list (list (if present "sentencepiece" "gpt2")
                          (car seen) (cadr seen)))
              (if present (list (list "space" :false)) nil))))
        (unless (equal actual-calls expected-calls)
          (error "Gemma3n vocab source case %s expected %S, got %S"
                 count expected-calls actual-calls)))
      (let* ((missing (make-symbol "missing"))
             (after (gethash "vocab_size_per_layer_input" hparams missing)))
        (unless (and (if has-key (equal after value) (eq after missing))
                     (= (gethash "vocab_size" hparams) 262400))
        (error "Gemma3n vocab hparams restoration case %s" count)))
    (setq count (1+ count))))
  (princ (format "Gemma3n vocab parity: %d cases passed\n" count)))

;;; convert-gemma3n-vocab-test.el ends here

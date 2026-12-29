;;; fuzz-runtime.el --- emit grammar or schema rows for the fuzz comparator -*- lexical-binding: t; -*-

(require 'base64)
(require 'nl-llm-grammar)
(require 'nl-llm-schema)

(let ((mode (getenv "NELISP_FUZZ_MODE"))
      (input-file (getenv "NELISP_FUZZ_INPUT")))
  (unless (and mode input-file) (error "Set NELISP_FUZZ_MODE and NELISP_FUZZ_INPUT"))
  (with-temp-buffer
    (insert-file-contents-literally input-file)
    (goto-char (point-min))
    (while (not (eobp))
      (let ((line (buffer-substring-no-properties
                   (line-beginning-position) (line-end-position))))
        (forward-line 1)
        (cond
         ((equal mode "grammar")
          (let* ((separator (string-match "\t" line))
                 (grammar-text (decode-coding-string
                                (base64-decode-string (substring line 0 separator))
                                'utf-8 t))
                 (candidate (base64-decode-string
                             (substring line (1+ separator))))
                 (parsed nil) (accepted nil) (done nil))
            (condition-case nil
                (let ((grammar (nl-llm-grammar-parse grammar-text)))
                  (setq parsed t)
                  (condition-case nil
                      (let* ((state (nl-llm-grammar-start grammar))
                             (next (nl-llm-grammar-accept state candidate)))
                        (setq accepted t done (nl-llm-grammar-done-p next)))
                    (error nil)))
              (error nil))
            (princ (format "%d\t%d\t%d\n" (if parsed 1 0)
                           (if accepted 1 0) (if done 1 0)))))
         ((equal mode "schema")
          (let ((schema (decode-coding-string (base64-decode-string line)
                                               'utf-8 t)))
            (condition-case nil
                (princ (concat "OK\t" (base64-encode-string
                                         (encode-coding-string
                                          (nl-llm-schema-to-grammar schema)
                                          'utf-8 t) t) "\n"))
              (error (princ "ERR\n")))))
         (t (error "Unknown fuzz mode: %s" mode)))))))

;;; fuzz-runtime.el ends here
